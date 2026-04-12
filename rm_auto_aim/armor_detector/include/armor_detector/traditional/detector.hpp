#ifndef TRADITIONAL_DETECTOR_HPP
#define TRADITIONAL_DETECTOR_HPP

#include <opencv2/core.hpp>
#include <opencv2/core/types.hpp>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "armor_detector/traditional/armor.hpp"
#include "armor_detector/traditional/number_classifier.hpp"
#include "auto_aim_interfaces/msg/debug_armors.hpp"
#include "auto_aim_interfaces/msg/debug_lights.hpp"

namespace rm_auto_aim
{
namespace traditional
{

class Detector
{
public:
  
  struct LightParams
  {
    double min_ratio;       
    double max_ratio;       
    double max_angle;       
    double min_fill_ratio;  
  };

  
  struct ArmorParams
  {
    double min_light_ratio;          
    double min_small_center_distance;  
    double max_small_center_distance;  
    double min_large_center_distance;  
    double max_large_center_distance;  
    double max_angle;                
  };

  
  Detector(const int & bin_thres, const int & color, const LightParams & l, const ArmorParams & a);

  
  std::vector<traditional::Armor> detect(const cv::Mat & input);

  
  cv::Mat preprocessImage(const cv::Mat & input);
  
  
  std::vector<traditional::Light> findLights(const cv::Mat & rgb_img, const cv::Mat & binary_img);
  
  
  std::vector<traditional::Armor> matchLights(const std::vector<traditional::Light> & lights);

  
  cv::Mat getAllNumbersImage();
  
  
  cv::Mat getBinaryImage() const;
  
  
  void drawResults(cv::Mat & img);

  
  int binary_thres;  
  int detect_color;  
  LightParams l;     
  ArmorParams a;     

  std::unique_ptr<NumberClassifier> classifier;  

  
  cv::Mat binary_img;  
  auto_aim_interfaces::msg::DebugLights debug_lights;  
  auto_aim_interfaces::msg::DebugArmors debug_armors;  

private:
  
  bool isLight(const traditional::Light & possible_light);
  
  
  bool containLight(
    const traditional::Light & light_1, const traditional::Light & light_2, const std::vector<traditional::Light> & lights);
  
  
  ArmorType isArmor(const traditional::Light & light_1, const traditional::Light & light_2);

  
  std::vector<traditional::Light> lights_;   
  std::vector<traditional::Armor> armors_;   
};

} 
} 

#endif 
