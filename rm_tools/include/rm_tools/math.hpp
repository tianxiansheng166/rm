#ifndef RM_TOOLS__MATH_HPP
#define RM_TOOLS__MATH_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <geometry_msgs/msg/quaternion.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>  
namespace rm_tools
{

double limit_rad(double angle);

Eigen::Vector3d eulers(
  Eigen::Quaterniond q, int axis0, int axis1, int axis2, bool extrinsic = false);

Eigen::Vector3d eulers(Eigen::Matrix3d R, int axis0, int axis1, int axis2, bool extrinsic = false);

Eigen::Matrix3d rotation_matrix(const Eigen::Vector3d & ypr);

Eigen::Vector3d xyz2ypd(const Eigen::Vector3d & xyz);

Eigen::MatrixXd xyz2ypd_jacobian(const Eigen::Vector3d & xyz);

Eigen::Vector3d ypd2xyz(const Eigen::Vector3d & ypd);

Eigen::MatrixXd ypd2xyz_jacobian(const Eigen::Vector3d & ypd);

double delta_time(
  const std::chrono::steady_clock::time_point & a, const std::chrono::steady_clock::time_point & b);

double get_abs_angle(const Eigen::Vector2d & vec1, const Eigen::Vector2d & vec2);

template <typename T>
T square(T const & a)
{
  return a * a;
};

double limit_min_max(double input, double min, double max);

inline Eigen::Vector3d getRPY(const Eigen::Matrix3d & R)
{
  double yaw = atan2(R(0, 1), R(0, 0));
  double c2 = Eigen::Vector2d(R(2, 2), R(1, 2)).norm();
  double pitch = atan2(-R(0, 2), c2);

  double s1 = sin(yaw);
  double c1 = cos(yaw);
  double roll = atan2(s1 * R(2, 0) - c1 * R(2, 1), c1 * R(1, 1) - s1 * R(1, 0));

  return -Eigen::Vector3d(roll, pitch, yaw);
}

template <typename _Tp, int _rows, int _cols, int _options, int _maxRows, int _maxCols>
cv::Mat eigenToCv(const Eigen::Matrix<_Tp, _rows, _cols, _options, _maxRows, _maxCols> & eigen_mat)
{
  cv::Mat cv_mat;
  cv::eigen2cv(eigen_mat, cv_mat);
  return cv_mat;
}

inline Eigen::MatrixXd cvToEigen(const cv::Mat & cv_mat) noexcept
{
  Eigen::MatrixXd eigen_mat = Eigen::MatrixXd::Zero(cv_mat.rows, cv_mat.cols);
  cv::cv2eigen(cv_mat, eigen_mat);
  return eigen_mat;
}

inline Eigen::Matrix<double, 3, 3> MatToMatrix(const cv::Mat & input_mat)
{
  Eigen::Matrix<double, 3, 3> output_eigen;
  output_eigen << input_mat.at<float>(0, 0), input_mat.at<float>(0, 1), input_mat.at<float>(0, 2),
    input_mat.at<float>(1, 0), input_mat.at<float>(1, 1), input_mat.at<float>(1, 2),
    input_mat.at<float>(2, 0), input_mat.at<float>(2, 1), input_mat.at<float>(2, 2);
  return output_eigen;
}

Eigen::Vector3d xyz2ypd(const Eigen::Vector3d & xyz);

void rotation_matrix(
  geometry_msgs::msg::Quaternion Quaternion, cv::Mat & dst, bool inverse = false);

void rotation_matrix(Eigen::Quaterniond Quaterniond, cv::Mat & dst, bool inverse = false);

geometry_msgs::msg::Quaternion ros_quaterniond(const cv::Mat & R);

Eigen::Quaterniond quaterniond(const cv::Mat & R);

Eigen::Vector3d eulers(cv::Mat R, int axis0, int axis1, int axis2, bool extrinsic = false);

}  

#endif  