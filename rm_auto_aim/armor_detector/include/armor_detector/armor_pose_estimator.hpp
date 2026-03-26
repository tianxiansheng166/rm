#ifndef ARMOR_DETECTOR_ARMOR_POSE_ESTIMATOR_HPP_
#define ARMOR_DETECTOR_ARMOR_POSE_ESTIMATOR_HPP_

#include <array>
#include <memory>
#include <vector>

#include <opencv2/opencv.hpp>

#include <Eigen/Dense>

#include <tf2_ros/buffer.h>

#include <geometry_msgs/msg/pose.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include "armor.hpp"
#include "auto_aim_interfaces/msg/armor.hpp"
#include "rm_tools/pnp_solver.hpp"

namespace rm_auto_aim
{

class ArmorPoseEstimator
{
public:
  
  explicit ArmorPoseEstimator(sensor_msgs::msg::CameraInfo::SharedPtr camera_info);

  
  std::vector<auto_aim_interfaces::msg::Armor> extractArmorPoses(
    std::vector<Armor> & armors, Eigen::Matrix3d R_imu_camera);

  
  
  
  bool is_optimize_yaw;          
  bool is_use_plus_pnp;         
  bool is_use_ternary;          
  mutable double gimbal_yaw;    

private:
  
  
  
  
  void sortPnPResult(
    const Armor & armor, std::vector<cv::Mat> & rvecs, std::vector<cv::Mat> & tvecs) const;

  
  Eigen::Matrix3d optimize_yaw(
    const Armor & armor, const Eigen::Vector3d & t_camera_armor,
    const Eigen::Matrix3d & R_camera_armor, Eigen::Matrix3d R_imu_camera) const;

  
  static Eigen::Vector3d rotationMatrixToRPY(const Eigen::Matrix3d & R);

  
  Eigen::Matrix3d ternary_optimize_yaw(
    const Armor & armor, const Eigen::Vector3d & t_camera_armor,
    Eigen::Matrix3d R_imu_camera) const;

  
  std::vector<cv::Point2f> get_reproject_points(const Armor & armor);

  
  
  
  
  double getPixelCost(
    double append_yaw, const Armor & armor, const Eigen::Vector3d & t_camera_armor,
    const Eigen::Matrix3d & R_imu_camera) const;

  
  double getAngleCost(
    double append_yaw, const Armor & armor, const Eigen::Vector3d & t_camera_armor,
    const Eigen::Matrix3d & R_imu_camera) const;

  
  double getYawByPixelCost(
    double left, double right, double epsilon, const Armor & armor,
    const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const;

  
  double getYawByAngleCost(
    double left, double right, double epsilon, const Armor & armor,
    const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const;

  
  double getYawByMix(double pixel_yaw, double angle_yaw) const;

  
  std::vector<Eigen::Vector2d> convertPointsToEigen(
    const std::vector<cv::Point2f> & image_point) const;

  
  
  
  Eigen::Matrix3d R_gimbal_camera_ideal;  
  std::unique_ptr<PnPSolver> pnp_solver_;  
};

}  
#endif  
