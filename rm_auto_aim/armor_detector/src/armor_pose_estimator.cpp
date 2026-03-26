#include "armor_detector/armor_pose_estimator.hpp"

#include <rclcpp/logger.hpp>

#include "armor_detector/armor.hpp"
#include "rm_tools/math.hpp"

namespace rm_auto_aim
{

ArmorPoseEstimator::ArmorPoseEstimator(sensor_msgs::msg::CameraInfo::SharedPtr camera_info)
{
  
  
  
  
  pnp_solver_ = std::make_unique<PnPSolver>(camera_info->k, camera_info->d);
  
  
  
  
  pnp_solver_->setObjectPoints(
    "small", Armor::buildObjectPoints<cv::Point3f>(SMALL_ARMOR_WIDTH, SMALL_ARMOR_HEIGHT));
  
  
  
  pnp_solver_->setObjectPoints(
    "large", Armor::buildObjectPoints<cv::Point3f>(LARGE_ARMOR_WIDTH, LARGE_ARMOR_HEIGHT));

  
  
  
  
  
  
  
  
  
  R_gimbal_camera_ideal = Eigen::Matrix3d::Identity();
  R_gimbal_camera_ideal << 0, 0, 1, -1, 0, 0, 0, -1, 0;
}

std::vector<auto_aim_interfaces::msg::Armor> ArmorPoseEstimator::extractArmorPoses(
  std::vector<Armor> & armors, Eigen::Matrix3d R_imu_camera)
{
  
  std::vector<auto_aim_interfaces::msg::Armor> armors_msg;
  
  
  for (auto & armor : armors) {
    
    
    
    if (!is_use_plus_pnp) armor.side_ratio = 1.0;
    
    
    std::vector<cv::Mat> rvecs, tvecs;
    
    
    
    
    
    
    
    
    
    
    if (
      pnp_solver_->solvePnPGeneric(
        armor.points, rvecs, tvecs, (armor.type == ArmorType::small ? "small" : "large"),
      armor.side_ratio)) {
      
      
      
      
      sortPnPResult(armor, rvecs, tvecs);
      
      
      
      
      cv::Mat rmat;
      cv::Rodrigues(rvecs[0], rmat);

      
      Eigen::Matrix3d R = rm_tools::cvToEigen(rmat);
      Eigen::Vector3d t = rm_tools::cvToEigen(tvecs[0]);

      
      
      
      double armor_roll_in_gimbal = rotationMatrixToRPY(R_gimbal_camera_ideal * R)[0] * 180 / M_PI;
      double armor_pitch_in_gimbal = rotationMatrixToRPY(R_gimbal_camera_ideal * R)[1] * 180 / M_PI;
      double armor_yaw_in_gimbal = rotationMatrixToRPY(R_gimbal_camera_ideal * R)[2] * 180 / M_PI;

      
      
      
      
      if (is_optimize_yaw && armor_roll_in_gimbal < 15) {
        if(is_use_ternary)
          
          R = ternary_optimize_yaw(armor, t, R_imu_camera);
        else
          
          R = optimize_yaw(armor, t, R, R_imu_camera);
      }

      
      
      
      Eigen::Quaterniond q(R);
      
      
      
      Eigen::Vector3d rpy = rotationMatrixToRPY(R_imu_camera * R) * 180 / M_PI;
      
      
      auto_aim_interfaces::msg::Armor armor_msg;

      
      armor_msg.type = ARMOR_TYPES[static_cast<int>(armor.type)];
      armor_msg.number = ARMOR_NAMES[static_cast<int>(armor.name)];
      armor_msg.color = COLORS[static_cast<int>(armor.color)];
      armor_msg.prob = armor.confidence;
      armor_msg.yaw = rpy(2);      
      armor_msg.pitch = rpy(1);    
      armor_msg.roll = rpy(0);     
      armor_msg.side_ratio = armor.side_ratio;

      
      
      
      armor_msg.pose.position.x = t(0);
      armor_msg.pose.position.y = t(1);
      armor_msg.pose.position.z = t(2);
      
      
      
      armor_msg.pose.orientation.x = q.x();
      armor_msg.pose.orientation.y = q.y();
      armor_msg.pose.orientation.z = q.z();
      armor_msg.pose.orientation.w = q.w();

      
      
      
      armor_msg.distance_to_image_center = pnp_solver_->calculateDistanceToCenter(armor.center);

      
      armor_msg.kpts.clear();
      for (const auto & pt : armor.points) {
        geometry_msgs::msg::Point point;
        point.x = pt.x;
        point.y = pt.y;
        armor_msg.kpts.emplace_back(point);
      }

      
      armors_msg.emplace_back(std::move(armor_msg));
    } else {
      
      
      RCLCPP_WARN(rclcpp::get_logger("armor_detector"), "PnP Failed!");
    }
  }

  return armors_msg;
}

Eigen::Vector3d ArmorPoseEstimator::rotationMatrixToRPY(const Eigen::Matrix3d & R)
{
  
  Eigen::Quaterniond q(R);
  
  tf2::Quaternion tf_q(q.x(), q.y(), q.z(), q.w());
  Eigen::Vector3d rpy;
  tf2::Matrix3x3(tf_q).getRPY(rpy[0], rpy[1], rpy[2]);
  return rpy;
}

void ArmorPoseEstimator::sortPnPResult(
  const Armor & armor, std::vector<cv::Mat> & rvecs, std::vector<cv::Mat> & tvecs) const
{
  
  
  
  constexpr float PROJECT_ERR_THRES = 3.0;

  
  
  
  
  cv::Mat & rvec1 = rvecs.at(0);
  cv::Mat & tvec1 = tvecs.at(0);
  cv::Mat & rvec2 = rvecs.at(1);
  cv::Mat & tvec2 = tvecs.at(1);

  
  
  
  cv::Mat R1_cv, R2_cv;
  cv::Rodrigues(rvec1, R1_cv);
  cv::Rodrigues(rvec2, R2_cv);

  
  Eigen::Matrix3d R1 = rm_tools::cvToEigen(R1_cv);
  Eigen::Matrix3d R2 = rm_tools::cvToEigen(R2_cv);

  
  
  
  
  auto rpy1 = rotationMatrixToRPY(R_gimbal_camera_ideal * R1);
  auto rpy2 = rotationMatrixToRPY(R_gimbal_camera_ideal * R2);

  
  
  
  
  
  std::string coord_frame_name = (armor.type == ArmorType::small ? "small" : "large");
  double error1 = pnp_solver_->calculateReprojectionError(
    armor.points, rvec1, tvec1, coord_frame_name, armor.side_ratio);
  double error2 = pnp_solver_->calculateReprojectionError(
    armor.points, rvec2, tvec2, coord_frame_name, armor.side_ratio);
  
  
  
  
  
  
  
  if (
    (error2 / error1 > PROJECT_ERR_THRES) || (rpy1[0] > 10 * 180 / M_PI) ||
    (rpy2[0] > 10 * 180 / M_PI)) {
    return;
  }

  
  
  
  
  
  
  
  double l_angle =
    std::atan2((armor.points[3] - armor.points[0]).y, (armor.points[3] - armor.points[0]).x) * 180 /
    M_PI;
    
  
  
  double r_angle =
    std::atan2((armor.points[2] - armor.points[1]).y, (armor.points[2] - armor.points[1]).x) * 180 /
    M_PI;
    
  
  double angle = (l_angle + r_angle) / 2;
  
  
  angle += 90.0;

  
  
  
  if (armor.name == ArmorName::outpost) angle = -angle;

  
  
  
  
  
  
  
  
  
  
  if ((angle > 0 && rpy1[2] > 0 && rpy2[2] < 0) || (angle < 0 && rpy1[2] < 0 && rpy2[2] > 0)) {
    
    std::swap(rvec1, rvec2);
    std::swap(tvec1, tvec2);
    RCLCPP_DEBUG(rclcpp::get_logger("armor_detector"), "PnP Solution 2 Selected");
  }
}

Eigen::Matrix3d ArmorPoseEstimator::optimize_yaw(
  const Armor & armor, const Eigen::Vector3d & t_camera_armor,
  const Eigen::Matrix3d & R_camera_armor, Eigen::Matrix3d R_imu_camera) const
{
  
  
  std::string coord_frame_name = (armor.type == ArmorType::small ? "small" : "large");

  
  
  constexpr double SEARCH_RANGE = 140;  

  
  
  
  Eigen::Matrix3d R_world_armor = R_imu_camera * R_camera_armor;
  
  
  Eigen::Vector3d armor_rpy_in_world = rotationMatrixToRPY(R_world_armor);

  
  
  auto yaw0 = rm_tools::limit_rad(armor_rpy_in_world[2] - SEARCH_RANGE / 2 * CV_PI / 180.0);
  
  
  
  
  
  auto pitch = (armor.name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;

  
  auto min_error = 1e10;
  double best_yaw = armor_rpy_in_world[2];

  
  
  
  for (int i = 0; i < SEARCH_RANGE; i++) {
    
    double yaw = rm_tools::limit_rad(yaw0 + i * CV_PI / 180.0);
    
    
    auto sin_yaw = std::sin(yaw);
    auto cos_yaw = std::cos(yaw);
    auto sin_pitch = std::sin(pitch);
    auto cos_pitch = std::cos(pitch);

    
    
    
    
    
    
    
    
    
    const Eigen::Matrix3d R_world_armor_new{
      {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
      {sin_yaw * cos_pitch, cos_yaw, sin_yaw * sin_pitch},
      {-sin_pitch, 0, cos_pitch}};

    
    
    
    Eigen::Matrix3d R_camera_armor_new = R_imu_camera.transpose() * R_world_armor_new;

    
    
    
    cv::Mat R_camera_armor_cv;
    cv::eigen2cv(R_camera_armor_new, R_camera_armor_cv);

    
    cv::Vec3d rvec;
    cv::Rodrigues(R_camera_armor_cv, rvec);
    
    
    cv::Vec3d tvec(t_camera_armor[0], t_camera_armor[1], t_camera_armor[2]);

    
    
    
    auto error = pnp_solver_->calculateReprojectionError(
      armor.points, rvec, tvec, coord_frame_name, armor.side_ratio);

    
    if (error < min_error) {
      min_error = error;
      best_yaw = yaw;
    }
  }
  
  
  
  auto sin_yaw = std::sin(best_yaw);
  auto cos_yaw = std::cos(best_yaw);
  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  
  const Eigen::Matrix3d R_world_armor_best{
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch, cos_yaw, sin_yaw * sin_pitch},
    {-sin_pitch, 0, cos_pitch}};

  
  return R_imu_camera.transpose() * R_world_armor_best;
}

Eigen::Matrix3d ArmorPoseEstimator::ternary_optimize_yaw(
  const Armor & armor, const Eigen::Vector3d & t_camera_armor,
  Eigen::Matrix3d R_imu_camera) const
{
  
  
  
  
  
  
  
  
  
  Eigen::Matrix3d R_gimbal_odom = R_imu_camera * R_gimbal_camera_ideal.inverse();
  
  
  Eigen::Vector3d imu_rpy = rotationMatrixToRPY(R_gimbal_odom);
  
  
  gimbal_yaw = imu_rpy[2];

  
  
  
  
  
  
  
  
  
  double angle_yaw = getYawByAngleCost(-(M_PI / 2), (M_PI / 2), 0.03, armor, t_camera_armor, R_imu_camera);
  double pixel_yaw = getYawByPixelCost(-(M_PI / 2), (M_PI / 2), 0.03, armor, t_camera_armor, R_imu_camera);
  
  
  
  double append_yaw = getYawByMix(pixel_yaw, angle_yaw);
  
  
  double optimized_yaw = gimbal_yaw + append_yaw;

  
  
  
  
  
  
  auto pitch = (armor.name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;

  
  auto sin_yaw = std::sin(optimized_yaw);
  auto cos_yaw = std::cos(optimized_yaw);
  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  
  const Eigen::Matrix3d R_world_armor_best{
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch, cos_yaw, sin_yaw * sin_pitch},
    {-sin_pitch, 0, cos_pitch}};

  
  return R_imu_camera.transpose() * R_world_armor_best;
}

double ArmorPoseEstimator::getYawByAngleCost(
  double left, double right, double epsilon, const Armor & armor,
  const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const
{
  while (right - left > epsilon) {
    double mid1 = left + (right - left) / 3;
    double mid2 = right - (right - left) / 3;

    double f1 = getAngleCost(mid1, armor, t_camera_armor, R_imu_camera);
    double f2 = getAngleCost(mid2, armor, t_camera_armor, R_imu_camera);

    
    

    if (f1 < f2) {
      right = mid2;
    } else {
      left = mid1;
    }
  }
  return (left + right) / 2;
}

double ArmorPoseEstimator::getYawByPixelCost(
  double left, double right, double epsilon, const Armor & armor,
  const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const
{
  while (right - left > epsilon) {
    double mid1 = left + (right - left) / 3;
    double mid2 = right - (right - left) / 3;

    double f1 = getPixelCost(mid1, armor, t_camera_armor, R_imu_camera);
    double f2 = getPixelCost(mid2, armor, t_camera_armor, R_imu_camera);

    
    

    if (f1 < f2) {
      right = mid2;
    } else {
      left = mid1;
    }
  }
  return (left + right) / 2;
}

double ArmorPoseEstimator::getYawByMix(double pixel_yaw, double angle_yaw) const
{
  double mid = 0.3;
  double len = 0.1;

  double ratio = 0.5 + 0.5 * sin(M_PI * (fabs(pixel_yaw) - mid) / len);
  double append_yaw;

  if ((fabs(pixel_yaw) > (mid - len / 2)) && (fabs(pixel_yaw) < (mid + len / 2))) {
    append_yaw = ratio * pixel_yaw + (1 - ratio) * angle_yaw;
  } else if (fabs(pixel_yaw) <= (mid - len / 2)) {
    append_yaw = angle_yaw;
  } else {
    append_yaw = pixel_yaw;
  }
  return append_yaw;
}

double ArmorPoseEstimator::getAngleCost(
  double append_yaw, const Armor & armor, const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const
{
  
  
  
  
  
  
  double yaw = gimbal_yaw + append_yaw;
  
  
  auto pitch = (armor.name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  
  
  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);
  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  
  
  
  
  const Eigen::Matrix3d R_world_armor_new{
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch, cos_yaw, sin_yaw * sin_pitch},
    {-sin_pitch, 0, cos_pitch}};

  
  Eigen::Matrix3d R_camera_armor_new = R_imu_camera.transpose() * R_world_armor_new;

  
  cv::Mat R_camera_armor_cv;
  cv::eigen2cv(R_camera_armor_new, R_camera_armor_cv);

  
  cv::Vec3d rvec;
  cv::Rodrigues(R_camera_armor_cv, rvec);
  cv::Vec3d tvec(t_camera_armor[0], t_camera_armor[1], t_camera_armor[2]);
  
  
  std::string coord_frame_name = (armor.type == ArmorType::small ? "small" : "large");
  
  
  
  
  
  auto reprojected_points = convertPointsToEigen(pnp_solver_->getReprojectionPoint(rvec, tvec, coord_frame_name));
  
  
  auto armor_image_points = convertPointsToEigen(armor.points); 
  
  
  int map[4] = {0, 1, 2, 3};

  
  
  
  
  
  
  double cost = 0.0;
  for (int i = 0; i < 4; i++) {
    
    int index_this = map[i];
    int index_next = map[(i + 1) % 4];
    
    
    
    Eigen::Vector2d pixel_line = armor_image_points[index_next] - armor_image_points[index_this];
    
    
    Eigen::Vector2d project_line = reprojected_points[index_next] - reprojected_points[index_this];
    
    
    
    double cos_angle = pixel_line.dot(project_line) / (pixel_line.norm() * project_line.norm());
    
    
    double angle_dist = fabs(acos(cos_angle));
    
    
    cost += angle_dist;
  }
  return cost;
}

double ArmorPoseEstimator::getPixelCost(
  double append_yaw, const Armor & armor, const Eigen::Vector3d & t_camera_armor, const Eigen::Matrix3d & R_imu_camera) const
{
  
  
  
  
  double yaw = gimbal_yaw + append_yaw;
  
  
  auto pitch = (armor.name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  
  
  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);
  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  
  
  
  
  const Eigen::Matrix3d R_world_armor_new{
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch, cos_yaw, sin_yaw * sin_pitch},
    {-sin_pitch, 0, cos_pitch}};

  
  Eigen::Matrix3d R_camera_armor_new = R_imu_camera.transpose() * R_world_armor_new;

  
  cv::Mat R_camera_armor_cv;
  cv::eigen2cv(R_camera_armor_new, R_camera_armor_cv);

  
  cv::Vec3d rvec;
  cv::Rodrigues(R_camera_armor_cv, rvec);
  cv::Vec3d tvec(t_camera_armor[0], t_camera_armor[1], t_camera_armor[2]);
  
  
  std::string coord_frame_name = (armor.type == ArmorType::small ? "small" : "large");
  
  
  
  
  
  
  auto reprojected_points = convertPointsToEigen(pnp_solver_->getReprojectionPoint(rvec, tvec, coord_frame_name,armor.side_ratio));
  
  
  auto armor_image_points = convertPointsToEigen(armor.points); 
  
  
  int map[4] = {0, 1, 2, 3};

  
  
  
  
  
  
  
  
  double cost = 0.0;
  for (int i = 0; i < 4; i++) {
    
    int index_this = map[i];
    int index_next = map[(i + 1) % 4];
    
    
    Eigen::Vector2d pixel_line = armor_image_points[index_next] - armor_image_points[index_this];
    
    
    Eigen::Vector2d project_line = reprojected_points[index_next] - reprojected_points[index_this];

    
    
    double this_dist = (armor_image_points[index_this] - reprojected_points[index_this]).norm();
    
    
    double next_dist = (armor_image_points[index_next] - reprojected_points[index_next]).norm();
    
    
    
    double line_dist = fabs(pixel_line.norm() - project_line.norm());

    
    
    
    
    
    
    
    double pixel_dist = (0.5 * (this_dist + next_dist) + line_dist) / pixel_line.norm();
    
    
    cost += pixel_dist;
  }
  return cost;
}

std::vector<Eigen::Vector2d> ArmorPoseEstimator::convertPointsToEigen(
  const std::vector<cv::Point2f> & image_point) const
{
  std::vector<Eigen::Vector2d> eigen_points;
  for (const auto & point : image_point) {
    eigen_points.push_back(Eigen::Vector2d(point.x, point.y));  
  }
  return eigen_points;
}

}  
