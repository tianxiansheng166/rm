#ifndef ARMOR_DETECTOR__PNP_SOLVER_HPP_
#define ARMOR_DETECTOR__PNP_SOLVER_HPP_

#include <geometry_msgs/msg/point.hpp>
#include <opencv2/core.hpp>

#include <array>
#include <vector>

#include "armor_detector/armor.hpp"

namespace rm_auto_aim
{

class PnPSolver
{
public:
  
  PnPSolver(
    const std::array<double, 9> & camera_matrix, 
    const std::vector<double> & distortion_coefficients);

  
  bool solvePnP(const Armor & armor, cv::Mat & rvec, cv::Mat & tvec);

  
  float calculateDistanceToCenter(const cv::Point2f & image_point);

private:
  cv::Mat camera_matrix_;     
  cv::Mat dist_coeffs_;       

  
  static constexpr float SMALL_ARMOR_WIDTH = 132;   
  static constexpr float SMALL_ARMOR_HEIGHT = 57;   
  static constexpr float LARGE_ARMOR_WIDTH = 223;   
  static constexpr float LARGE_ARMOR_HEIGHT = 57;   

  
  std::vector<cv::Point3f> small_armor_points_;  
  std::vector<cv::Point3f> large_armor_points_;  
};

}  

#endif  
