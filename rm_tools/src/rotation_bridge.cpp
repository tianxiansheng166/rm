#include "rm_tools/rotation_bridge.hpp"

#include <rclcpp/logging.hpp>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/quaternion.hpp>
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>     
#include <opencv2/core/eigen.hpp>  
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <stdexcept>

namespace rm_tools::tf
{

double rot_bridge::limit_rad(double angle)
{
  while (angle > CV_PI) angle -= 2 * CV_PI;
  while (angle <= -CV_PI) angle += 2 * CV_PI;
  return angle;
}

rot_bridge::rot_bridge(const geometry_msgs::msg::Quaternion q) {
  q_ = Eigen::Quaterniond(q.w, q.x, q.y, q.z);
  q_.normalize();
}

rot_bridge::rot_bridge(const tf2::Quaternion q) {
  q_ = Eigen::Quaterniond(q.w(),q.x(),q.y(),q.z());
  q_.normalize();
}

rot_bridge::rot_bridge(const cv::Mat &R) {
  cv::Mat rmat;
  if (R.rows == 3 && R.cols == 1) {
    cv::Rodrigues(R, rmat);
  } else if (R.rows == 3 && R.cols == 3) {
    rmat = R;
  } else {
    RCLCPP_ERROR(
      rclcpp::get_logger("rm_tools"),
      "用于转换成四元数的 R 格式不对！R既不是旋转向量也不是旋转矩阵");
    q_ = Eigen::Quaterniond(1.0, 0.0, 0.0, 0.0);  
  }

  Eigen::Matrix3d rmat_eigen;
  cv::cv2eigen(rmat, rmat_eigen);
  q_ = Eigen::Quaterniond(rmat_eigen);
}

rot_bridge::rot_bridge(
  const Eigen::Vector3d eulers, int axis0, int axis1, int axis2, bool extrinsic)
{
  
  if (axis0 < 0 || axis0 > 2 || axis1 < 0 || axis1 > 2 || axis2 < 0 || axis2 > 2) {
    throw std::invalid_argument("Axis indices must be 0 (x), 1 (y), or 2 (z)");
  }

  
  int axes[3];
  double angles[3];

  if (extrinsic) {
    
    axes[0] = axis2;
    angles[0] = eulers[2];
    axes[1] = axis1;
    angles[1] = eulers[1];
    axes[2] = axis0;
    angles[2] = eulers[0];
  } else {
    
    axes[0] = axis0;
    angles[0] = eulers[0];
    axes[1] = axis1;
    angles[1] = eulers[1];
    axes[2] = axis2;
    angles[2] = eulers[2];
  }

  
  Eigen::AngleAxisd rot0(angles[0], getAxisVector(axes[0]));
  Eigen::AngleAxisd rot1(angles[1], getAxisVector(axes[1]));
  Eigen::AngleAxisd rot2(angles[2], getAxisVector(axes[2]));

  
  q_ = Eigen::Quaterniond(rot2 * rot1 * rot0);

  
  q_.normalize();
}

geometry_msgs::msg::Quaternion rot_bridge::ros_quaternion() { 
  geometry_msgs::msg::Quaternion q;
  q.set__w(q_.w());
  q.set__x(q_.x());
  q.set__y(q_.y());
  q.set__z(q_.z());
  return q;
}

tf2::Quaternion rot_bridge::tf2_quaternion() { 
  return tf2::Quaternion(q_.x(),q_.y(),q_.z(),q_.w());
}

void rot_bridge::rmat(cv::Mat &dst) {
  Eigen::Matrix3d rmat_eigen(q_);
  cv::eigen2cv(rmat_eigen, dst);
}

void rot_bridge::rvec(cv::Mat &dst) {
  cv::Mat rmat;
  this->rmat(rmat);
  cv::Rodrigues(rmat, dst);
}

Eigen::Vector3d rot_bridge::eulers(int axis0, int axis1, int axis2, bool extrinsic)
{
  if (!extrinsic) std::swap(axis0, axis2);

  auto i = axis0, j = axis1, k = axis2;
  auto is_proper = (i == k);
  if (is_proper) k = 3 - i - j;
  auto sign = (i - j) * (j - k) * (k - i) / 2;

  double a, b, c, d;
  Eigen::Vector4d xyzw = q_.coeffs();
  if (is_proper) {
    a = xyzw[3];
    b = xyzw[i];
    c = xyzw[j];
    d = xyzw[k] * sign;
  } else {
    a = xyzw[3] - xyzw[j];
    b = xyzw[i] + xyzw[k] * sign;
    c = xyzw[j] + xyzw[3];
    d = xyzw[k] * sign - xyzw[i];
  }

  Eigen::Vector3d eulers;
  auto n2 = a * a + b * b + c * c + d * d;
  eulers[1] = std::acos(2 * (a * a + b * b) / n2 - 1);

  auto half_sum = std::atan2(b, a);
  auto half_diff = std::atan2(-d, c);

  auto eps = 1e-7;
  auto safe1 = std::abs(eulers[1]) >= eps;
  auto safe2 = std::abs(eulers[1] - CV_PI) >= eps;
  auto safe = safe1 && safe2;
  if (safe) {
    eulers[0] = half_sum + half_diff;
    eulers[2] = half_sum - half_diff;
  } else {
    if (!extrinsic) {
      eulers[0] = 0;
      if (!safe1) eulers[2] = 2 * half_sum;
      if (!safe2) eulers[2] = -2 * half_diff;
    } else {
      eulers[2] = 0;
      if (!safe1) eulers[0] = 2 * half_sum;
      if (!safe2) eulers[0] = 2 * half_diff;
    }
  }

  for (int i = 0; i < 3; i++) eulers[i] = limit_rad(eulers[i]);

  if (!is_proper) {
    eulers[2] *= sign;
    eulers[1] -= CV_PI / 2;
  }

  if (!extrinsic) std::swap(eulers[0], eulers[2]);

  return eulers;
}

} 

namespace rm_tools
{
bool is_valid_rotation_matrix(const cv::Mat & R)
{
  if (R.empty()) return true;
  if (R.rows != 3 || R.cols != 3) return true;
  if (R.type() != CV_64F) return true;

  
  cv::Mat R_transpose = R.t();
  cv::Mat should_be_identity = R * R_transpose;

  cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
  double norm = cv::norm(should_be_identity - identity);

  if (norm > 1e-6) {
    RCLCPP_WARN(rclcpp::get_logger("rm_tools"), "警告：旋转矩阵不是正交的，误差：%lf", norm);
  }

  return norm > 0.01;  
}

} 
