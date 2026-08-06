#include "gcopter_optimizer.h"

#include <ros/console.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace gcopter {

// ============================================================
//  time mapping
// ============================================================

template <typename EIGENVEC>
void GcopterWayptS3::forwardT(const Eigen::VectorXd &tau, EIGENVEC &T) {
  const int n = tau.size();
  T.resize(n);
  for (int i = 0; i < n; i++) {
    if (tau(i) > 0.0) {
      T(i) = (0.5 * tau(i) + 1.0) * tau(i) + 1.0;
    } else {
      T(i) = 1.0 / ((0.5 * tau(i) - 1.0) * tau(i) + 1.0);
    }
  }
}

template <typename EIGENVEC>
void GcopterWayptS3::backwardT(const Eigen::VectorXd &T, EIGENVEC &tau) {
  const int n = T.size();
  tau.resize(n);
  for (int i = 0; i < n; i++) {
    if (T(i) > 1.0) {
      tau(i) = std::sqrt(2.0 * T(i) - 1.0) - 1.0;
    } else {
      tau(i) = 1.0 - std::sqrt(2.0 / T(i) - 1.0);
    }
  }
}

template <typename EIGENVEC>
void GcopterWayptS3::backwardGradT(const Eigen::VectorXd &tau, const Eigen::VectorXd &gradT, EIGENVEC &gradTau) {
  const int n = tau.size();
  gradTau.resize(n);
  for (int i = 0; i < n; i++) {
    if (tau(i) > 0) {
      gradTau(i) = gradT(i) * (tau(i) + 1.0);
    } else {
      double den = (0.5 * tau(i) - 1.0) * tau(i) + 1.0;
      gradTau(i) = gradT(i) * (1.0 - tau(i)) / (den * den);
    }
  }
}

template void GcopterWayptS3::forwardT<Eigen::VectorXd>(const Eigen::VectorXd &, Eigen::VectorXd &);
template void GcopterWayptS3::forwardT<Eigen::Map<Eigen::VectorXd>>(const Eigen::VectorXd &,
                                                                    Eigen::Map<Eigen::VectorXd> &);
template void GcopterWayptS3::backwardT<Eigen::VectorXd>(const Eigen::VectorXd &, Eigen::VectorXd &);
template void GcopterWayptS3::backwardT<Eigen::Map<Eigen::VectorXd>>(const Eigen::VectorXd &,
                                                                     Eigen::Map<Eigen::VectorXd> &);
template void GcopterWayptS3::backwardGradT<Eigen::VectorXd>(const Eigen::VectorXd &, const Eigen::VectorXd &,
                                                             Eigen::VectorXd &);
template void GcopterWayptS3::backwardGradT<Eigen::Map<Eigen::VectorXd>>(const Eigen::VectorXd &,
                                                                         const Eigen::VectorXd &,
                                                                         Eigen::Map<Eigen::VectorXd> &);

// ============================================================
//  smoothed L1
// ============================================================

static inline bool smoothedL1(double x, double mu, double &f, double &df) {
  if (x < 0.0) {
    return false;
  } else if (x > mu) {
    f = x - 0.5 * mu;
    df = 1.0;
    return true;
  } else {
    double xdmu = x / mu;
    double sqrxdmu = xdmu * xdmu;
    double mumxd2 = mu - 0.5 * x;
    f = mumxd2 * sqrxdmu * xdmu;
    df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
    return true;
  }
}

// ============================================================
//  setup
// ============================================================

bool GcopterWayptS3::setup(double timeWeight, const Eigen::Matrix3d &initialPVA, const Eigen::Matrix3d &terminalPVA,
                           const Eigen::Matrix3Xd &_waypoints, double smoothingFactor, int integralResolution,
                           const Eigen::VectorXd &magnitudeBounds, const Eigen::VectorXd &penaltyWeights,
                           const std::vector<Eigen::MatrixX4d> &hPolys, double weightPos) {
  rho = timeWeight;
  headPVA = initialPVA;
  tailPVA = terminalPVA;
  waypoints = _waypoints;

  smoothEps = smoothingFactor;
  integralRes = integralResolution;
  magnitudeBd = magnitudeBounds;
  penaltyWt = penaltyWeights;

  // --- SFC ---
  hasSfc_ = !hPolys.empty() && weightPos > 0.0;
  if (hasSfc_) {
    hPolys_ = hPolys;
    weightPos_ = weightPos;
  }

  const int N = static_cast<int>(waypoints.cols());
  const bool hasWaypoints = (N > 0);

  if (hasWaypoints) {
    pieceN = (N + 1) * 2;
  } else if (hasSfc_) {
    pieceN = static_cast<int>(hPolys_.size());
  } else {
    pieceN = 2;  // degenerate: start → end directly
  }
  temporalDim = pieceN;

  if (hasWaypoints) {
    spatialDim = (N + 1) * 3;
    minco.setConditions(headPVA, tailPVA, pieceN);
    points.resize(3, 2 * N + 1);
    free_points.resize(3, N + 1);
    gradByPoints.resize(3, N + 1);
  } else {
    // No waypoints: all interior junction points are free
    spatialDim = 3 * (pieceN - 1);
    minco.setConditions(headPVA, tailPVA, pieceN);
    points.resize(3, pieceN - 1);
    free_points.resize(3, pieceN - 1);
    gradByPoints.resize(3, pieceN - 1);
  }
  times.resize(pieceN);
  gradByTimes.resize(pieceN);
  partialGradByCoeffs.resize(6 * pieceN, 3);
  partialGradByTimes.resize(pieceN);

  // --- hIdx: piece → polytope mapping ---
  if (hasSfc_) {
    const int P = static_cast<int>(hPolys_.size());
    hIdx_.resize(pieceN);
    for (int i = 0; i < pieceN; i++) {
      hIdx_[i] = std::min(i * P / pieceN, P - 1);
    }
  }

  return true;
}

// ============================================================
//  setInitial
// ============================================================

void GcopterWayptS3::setInitial() {
  const double allocationSpeed = magnitudeBd(0);
  const double minPieceTime = 0.05;
  const double initSpeed = allocationSpeed * 0.5;

  if (waypoints.cols() == 0) {
    const int NP = static_cast<int>(points.cols());  // pieceN - 1
    const double totalDist = (tailPVA.col(0) - headPVA.col(0)).norm();

    // Distribute free points along straight line from head to tail
    for (int i = 0; i < NP; i++) {
      double alpha = static_cast<double>(i + 1) / (NP + 1);
      free_points.col(i) = headPVA.col(0) + alpha * (tailPVA.col(0) - headPVA.col(0));
      for (int j = 0; j < 3; j++) {
        free_points(j, i) += 0.001 * (static_cast<double>(rand()) / RAND_MAX - 0.5);
      }
      points.col(i) = free_points.col(i);
    }
    for (int i = 0; i < pieceN; i++) {
      times(i) = std::max(totalDist / (NP + 1) / initSpeed, minPieceTime);
    }
  } else {
    const int N = static_cast<int>(waypoints.cols());
    free_points.resize(3, N + 1);

    free_points.col(0) = (waypoints.col(0) + headPVA.col(0)) / 2.0;

    for (int i = 0; i < N - 1; i++) {
      free_points.col(i + 1) = (waypoints.col(i) + waypoints.col(i + 1)) / 2.0;
    }

    free_points.rightCols(1) = (waypoints.rightCols(1) + tailPVA.col(0)) / 2.0;

    for (int i = 0; i < free_points.cols(); i++) {
      for (int j = 0; j < 3; j++) {
        free_points(j, i) += 0.001 * (static_cast<double>(rand()) / RAND_MAX - 0.5);
      }
    }

    for (int i = 0; i < N; i++) {
      points.col(2 * i) = free_points.col(i);
      points.col(2 * i + 1) = waypoints.col(i);
    }
    points.rightCols(1) = free_points.rightCols(1);

    Eigen::Vector3d lastP = headPVA.col(0);
    for (int i = 0; i < N; i++) {
      Eigen::Vector3d curP = points.col(2 * i);
      times(2 * i) = std::max((curP - lastP).norm() / initSpeed, minPieceTime);
      lastP = curP;
      curP = points.col(2 * i + 1);
      times(2 * i + 1) = std::max((curP - lastP).norm() / initSpeed, minPieceTime);
      lastP = curP;
    }
    times(2 * N) = std::max((points.rightCols(1) - lastP).norm() / initSpeed, minPieceTime);
    times(2 * N + 1) = std::max((tailPVA.col(0) - points.rightCols(1)).norm() / initSpeed, minPieceTime);
  }
}

// ============================================================
//  attachPenaltyFunctional  (vel / acc / jerk + SFC position)
// ============================================================

void GcopterWayptS3::attachPenaltyFunctional(const Eigen::VectorXd &T, const Eigen::MatrixX3d &coeffs,
                                             double smoothFactor, int integralResolution,
                                             const Eigen::VectorXd &magnitudeBounds,
                                             const Eigen::VectorXd &penaltyWeights, bool hasSfc, double weightPos,
                                             const std::vector<Eigen::MatrixX4d> &hPolys, const std::vector<int> &hIdx,
                                             double &cost, Eigen::VectorXd &gradT, Eigen::MatrixX3d &gradC) {
  const double vmax = magnitudeBounds(0);
  const double amax = magnitudeBounds(1);
  const double jmax = magnitudeBounds(2);

  const double vmaxSqr = vmax * vmax;
  const double amaxSqr = amax * amax;
  const double jmaxSqr = jmax * jmax;

  const double weightVel = penaltyWeights(0);
  const double weightAcc = penaltyWeights(1);
  const double weightJer = penaltyWeights(2);

  Eigen::Vector3d pos, vel, acc, jer, sna;
  double step, alpha;
  double s1, s2, s3, s4, s5;
  Eigen::Matrix<double, 6, 1> beta0, beta1, beta2, beta3, beta4;

  double violaPos, violaPosPena, violaPosPenaD;
  double violaVel, violaVelPena, violaVelPenaD;
  double violaAcc, violaAccPena, violaAccPenaD;
  double violaJer, violaJerPena, violaJerPenaD;
  Eigen::Matrix<double, 6, 3> gradViolaVc, gradViolaAc, gradViolaJc;
  double gradViolaVt, gradViolaAt, gradViolaJt;
  double node;
  Eigen::Vector3d outerNormal, gradPos;

  const int pieceNum = static_cast<int>(T.size());
  const double integralFrac = 1.0 / integralResolution;

  for (int i = 0; i < pieceNum; i++) {
    const Eigen::Matrix<double, 6, 3> &c = coeffs.block<6, 3>(i * 6, 0);
    step = T(i) * integralFrac;
    for (int j = 0; j <= integralResolution; j++) {
      s1 = j * step;
      s2 = s1 * s1;
      s3 = s2 * s1;
      s4 = s2 * s2;
      s5 = s4 * s1;
      beta0(0) = 1.0, beta0(1) = s1, beta0(2) = s2, beta0(3) = s3, beta0(4) = s4, beta0(5) = s5;
      beta1(0) = 0.0, beta1(1) = 1.0, beta1(2) = 2.0 * s1, beta1(3) = 3.0 * s2, beta1(4) = 4.0 * s3,
      beta1(5) = 5.0 * s4;
      beta2(0) = 0.0, beta2(1) = 0.0, beta2(2) = 2.0, beta2(3) = 6.0 * s1, beta2(4) = 12.0 * s2, beta2(5) = 20.0 * s3;
      beta3(0) = 0.0, beta3(1) = 0.0, beta3(2) = 0.0, beta3(3) = 6.0, beta3(4) = 24.0 * s1, beta3(5) = 60.0 * s2;
      beta4(0) = 0.0, beta4(1) = 0.0, beta4(2) = 0.0, beta4(3) = 0.0, beta4(4) = 24.0, beta4(5) = 120.0 * s1;
      pos = c.transpose() * beta0;
      vel = c.transpose() * beta1;
      acc = c.transpose() * beta2;
      jer = c.transpose() * beta3;
      sna = c.transpose() * beta4;
      alpha = j * integralFrac;
      node = (j == 0 || j == integralResolution) ? 0.5 : 1.0;

      // ---- SFC polytope position constraint ----
      if (hasSfc) {
        gradPos.setZero();
        int L = hIdx[i];
        int K = hPolys[L].rows();
        for (int k = 0; k < K; k++) {
          outerNormal = hPolys[L].block<1, 3>(k, 0);
          violaPos = outerNormal.dot(pos) + hPolys[L](k, 3);
          if (smoothedL1(violaPos, smoothFactor, violaPosPena, violaPosPenaD)) {
            gradPos += weightPos * violaPosPenaD * outerNormal;
            cost += node * step * weightPos * violaPosPena;
          }
        }
        // Propogate position gradient to coefficients and time
        if (gradPos.squaredNorm() > 0.0) {
          gradC.block<6, 3>(i * 6, 0) += node * step * beta0 * gradPos.transpose();
          gradT(i) += node * step * (alpha * gradPos.dot(vel));
        }
      }

      // ---- Velocity penalty ----
      violaVel = vel.squaredNorm() - vmaxSqr;
      if (weightVel > 0 && smoothedL1(violaVel, smoothFactor, violaVelPena, violaVelPenaD)) {
        gradViolaVc = 2.0 * beta1 * vel.transpose();
        gradViolaVt = 2.0 * alpha * vel.transpose() * acc;
        gradC.block<6, 3>(i * 6, 0) += node * step * weightVel * violaVelPenaD * gradViolaVc;
        gradT(i) += node * (weightVel * violaVelPenaD * gradViolaVt * step + weightVel * violaVelPena * integralFrac);
        cost += node * step * weightVel * violaVelPena;
      }

      // ---- Acceleration penalty ----
      violaAcc = acc.squaredNorm() - amaxSqr;
      if (weightAcc > 0 && smoothedL1(violaAcc, smoothFactor, violaAccPena, violaAccPenaD)) {
        gradViolaAc = 2.0 * beta2 * acc.transpose();
        gradViolaAt = 2.0 * alpha * acc.transpose() * jer;
        gradC.block<6, 3>(i * 6, 0) += node * step * weightAcc * violaAccPenaD * gradViolaAc;
        gradT(i) += node * (weightAcc * violaAccPenaD * gradViolaAt * step + weightAcc * violaAccPena * integralFrac);
        cost += node * step * weightAcc * violaAccPena;
      }

      // ---- Jerk penalty ----
      violaJer = jer.squaredNorm() - jmaxSqr;
      if (weightJer > 0.0 && smoothedL1(violaJer, smoothFactor, violaJerPena, violaJerPenaD)) {
        gradViolaJc = 2.0 * beta3 * jer.transpose();
        gradViolaJt = 2.0 * alpha * jer.transpose() * sna;
        gradC.block<6, 3>(i * 6, 0) += node * step * weightJer * violaJerPenaD * gradViolaJc;
        gradT(i) += node * (weightJer * violaJerPenaD * gradViolaJt * step + weightJer * violaJerPena * integralFrac);
        cost += node * step * weightJer * violaJerPena;
      }
    }
  }
}

// ============================================================
//  costFunctional  (L-BFGS callback)
// ============================================================

double GcopterWayptS3::costFunctional(void *ptr, const Eigen::VectorXd &x, Eigen::VectorXd &g) {
  GcopterWayptS3 &obj = *reinterpret_cast<GcopterWayptS3 *>(ptr);
  const int dimTau = obj.temporalDim;
  const int dimXi = obj.spatialDim;
  const double weightT = obj.rho;

  Eigen::Map<const Eigen::VectorXd> tau(x.data(), dimTau);
  Eigen::Map<const Eigen::VectorXd> xi(x.data() + dimTau, dimXi);
  Eigen::Map<Eigen::VectorXd> gradTau(g.data(), dimTau);
  Eigen::Map<Eigen::VectorXd> gradXi(g.data() + dimTau, dimXi);

  obj.iter_num++;

  forwardT(tau, obj.times);

  const bool hasWpts = (obj.waypoints.cols() > 0);
  for (int i = 0; i < obj.free_points.cols(); i++) {
    obj.free_points.col(i) = xi.segment<3>(3 * i);
    if (hasWpts) {
      obj.points.col(i * 2) = obj.free_points.col(i);  // even indices only
    } else {
      obj.points.col(i) = obj.free_points.col(i);  // 1:1
    }
  }

  double cost = 0.0;
  obj.minco.setParameters(obj.points, obj.times);
  obj.minco.getEnergy(cost);
  const double energyCost = cost;  // snapshot before penalties
  obj.partialGradByCoeffs.setZero();
  obj.partialGradByTimes.setZero();
  obj.minco.getEnergyPartialGradByCoeffs(obj.partialGradByCoeffs);
  obj.minco.getEnergyPartialGradByTimes(obj.partialGradByTimes);

  attachPenaltyFunctional(obj.times, obj.minco.getCoeffs(), obj.smoothEps, obj.integralRes, obj.magnitudeBd,
                          obj.penaltyWt, obj.hasSfc_, obj.weightPos_, obj.hPolys_, obj.hIdx_, cost,
                          obj.partialGradByTimes, obj.partialGradByCoeffs);
  const double penaltyCost = cost - energyCost;

  obj.minco.propogateGrad(obj.partialGradByCoeffs, obj.partialGradByTimes, obj.gradByPoints, obj.gradByTimes);

  const double timeCost = weightT * obj.times.sum();
  cost += timeCost;
  obj.gradByTimes.array() += weightT;

  backwardGradT(tau, obj.gradByTimes, gradTau);

  if (hasWpts) {
    for (int i = 0, idx = 0; i < obj.gradByPoints.cols(); i++) {
      if (i % 2 == 0) {
        gradXi.segment<3>(3 * idx) = obj.gradByPoints.col(i);
        idx++;
      }
    }
  } else {
    for (int i = 0; i < obj.gradByPoints.cols(); i++) {
      gradXi.segment<3>(3 * i) = obj.gradByPoints.col(i);
    }
  }

  // --- diagnostic: first call ---
  if (obj.iter_num == 1) {
    double gTau_norm = gradTau.norm();
    double gXi_norm = gradXi.norm();
    ROS_INFO("  [Opt] iter=%d  cost=%.2f (energy=%.2f, penalty=%.2f, time=%.2f)  |gTau|=%.1f  |gXi|=%.1f",
             obj.iter_num, cost, energyCost, penaltyCost, timeCost, gTau_norm, gXi_norm);
  }

  return cost;
}

// ============================================================
//  optimize
// ============================================================

double GcopterWayptS3::optimize(Trajectory<5> &traj, double relCostTol) {
  Eigen::VectorXd x(temporalDim + spatialDim);
  Eigen::Map<Eigen::VectorXd> tau_map(x.data(), temporalDim);
  Eigen::Map<Eigen::VectorXd> xi_map(x.data() + temporalDim, spatialDim);

  setInitial();
  for (int i = 0; i < free_points.cols(); i++) {
    xi_map.segment<3>(3 * i) = free_points.col(i);
  }
  backwardT(times, tau_map);

  iter_num = 0;
  double minCost;

  lbfgs_params.mem_size = 256;
  lbfgs_params.past = 3;
  lbfgs_params.min_step = 1.0e-12;
  lbfgs_params.g_epsilon = 1.0e-8;
  lbfgs_params.delta = relCostTol;

  int ret = lbfgs::lbfgs_optimize(x, minCost, &GcopterWayptS3::costFunctional, nullptr, nullptr, this, lbfgs_params);

  if (ret >= 0) {
    forwardT(tau_map, times);
    minco.setConditions(headPVA, tailPVA, temporalDim);
    minco.setParameters(points, times);
    minco.getTrajectory(traj);
  } else {
    traj.clear();
    minCost = INFINITY;
    std::cout << " -- [WayptS3] optimization failed: " << lbfgs::lbfgs_strerror(ret) << std::endl;
  }

  return minCost;
}

}  // namespace gcopter
