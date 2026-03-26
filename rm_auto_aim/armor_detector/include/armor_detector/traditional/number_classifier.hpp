#ifndef TRADITIONAL_NUMBER_CLASSIFIER_HPP
#define TRADITIONAL_NUMBER_CLASSIFIER_HPP

#include <opencv2/opencv.hpp>

#include <cstddef>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "armor_detector/traditional/armor.hpp"

namespace rm_auto_aim
{
namespace traditional
{

class NumberClassifier
{
public:
  
  NumberClassifier(
    const std::string & model_path, const std::string & label_path, const double threshold,
    const std::vector<std::string> & ignore_classes = {});

  
  void extractNumbers(const cv::Mat & src, std::vector<traditional::Armor> & armors);

  
  void classify(std::vector<traditional::Armor> & armors);

  double threshold;  

private:
  cv::dnn::Net net_;  
  std::vector<std::string> class_names_;  
  std::vector<std::string> ignore_classes_;  
};

} 
} 

#endif 
