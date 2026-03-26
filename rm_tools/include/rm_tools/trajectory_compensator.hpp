#ifndef ARMOR_SOLVER__TRAJECTORY_COMPENSATOR_HPP_
#define ARMOR_SOLVER__TRAJECTORY_COMPENSATOR_HPP_

#include <Eigen/Dense>
#include <memory>
#include <tuple>

namespace rm_tools
{

class TrajectoryCompensator
{
public:
  TrajectoryCompensator() = default;
  virtual ~TrajectoryCompensator() = default;

  
  bool compensate(const Eigen::Vector3d & target_position, double & pitch) const noexcept;

  virtual double getFlyingTime(const Eigen::Vector3d & target_position) const noexcept = 0;

  std::vector<std::pair<double, double>> getTrajectory(
    double distance, double angle) const noexcept;

  double velocity = 15.0;
  int iteration_times = 20;
  double gravity = 9.8;
  double resistance = 0.01;

protected:
  
  virtual double calculateTrajectory(const double x, const double angle) const noexcept = 0;
};

class IdealCompensator : public TrajectoryCompensator
{
public:
  double getFlyingTime(const Eigen::Vector3d & target_position) const noexcept override;

protected:
  double calculateTrajectory(const double x, const double angle) const noexcept override;
};

class ResistanceCompensator : public TrajectoryCompensator
{
public:
  double getFlyingTime(const Eigen::Vector3d & target_position) const noexcept override;

protected:
  double calculateTrajectory(const double x, const double angle) const noexcept override;
};

class CompensatorFactory
{
public:
  static std::unique_ptr<TrajectoryCompensator> createCompensator(const std::string & type)
  {
    if (type == "ideal") {
      return std::make_unique<IdealCompensator>();
    } else if (type == "resistance") {
      return std::make_unique<ResistanceCompensator>();
    } else {
      return nullptr;
    }
  }

private:
  CompensatorFactory() = delete;
  ~CompensatorFactory() = delete;
};

}  
#endif
