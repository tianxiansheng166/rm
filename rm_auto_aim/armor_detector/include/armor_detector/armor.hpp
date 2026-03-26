#ifndef ARMOR_HPP
#define ARMOR_HPP

#include <Eigen/Dense>

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace rm_auto_aim
{

constexpr double SMALL_ARMOR_WIDTH = 132.0 / 1000.0;  

constexpr double SMALL_ARMOR_HEIGHT = 55.0 / 1000.0;  

constexpr double LARGE_ARMOR_WIDTH = 225.0 / 1000.0;

constexpr double LARGE_ARMOR_HEIGHT = 55.0 / 1000.0;  

constexpr double FIFTTEN_DEGREE_RAD = 15 * CV_PI / 180;

enum Color { red, blue, extinguish, purple };

const std::vector<std::string> COLORS = {"red", "blue", "extinguish", "purple"};

enum ArmorType { big, small };

const std::vector<std::string> ARMOR_TYPES = {"big", "small"};

enum ArmorName { one, two, three, four, five, sentry, outpost, base, not_armor };

const std::vector<std::string> ARMOR_NAMES = {"one",    "two",     "three", "four",     "five",
                                              "sentry", "outpost", "base",  "not_armor"};

enum ArmorPriority { first = 1, second, third, forth, fifth };

const std::vector<std::tuple<Color, ArmorName, ArmorType>> armor_properties = {
  {blue, sentry, small},     {red, sentry, small},     {extinguish, sentry, small},
  {blue, one, small},        {red, one, small},        {extinguish, one, small},
  {blue, two, small},        {red, two, small},        {extinguish, two, small},
  {blue, three, small},      {red, three, small},      {extinguish, three, small},
  {blue, four, small},       {red, four, small},       {extinguish, four, small},
  {blue, five, small},       {red, five, small},       {extinguish, five, small},
  {blue, outpost, small},    {red, outpost, small},    {extinguish, outpost, small},
  {blue, base, big},         {red, base, big},         {extinguish, base, big},      {purple, base, big},       
  {blue, base, small},       {red, base, small},       {extinguish, base, small},    {purple, base, small},    
  {blue, three, big},        {red, three, big},        {extinguish, three, big}, 
  {blue, four, big},         {red, four, big},         {extinguish, four, big},  
  {blue, five, big},         {red, five, big},         {extinguish, five, big}};

struct Lightbar
{
  
  
  Color color;                 
  cv::Point2f center;          
  cv::Point2f top;             
  cv::Point2f bottom;          
  cv::Point2f top2bottom;      
  std::vector<cv::Point2f> points;  

  double angle;                
  double angle_error;          
  double length;               
  double width;                
  double ratio;                

  std::vector<cv::Point> contour;      
  cv::RotatedRect rotated_rect;         

  
  
  Lightbar(const cv::RotatedRect & rotated_rect, const std::vector<cv::Point> & contour);
  
  
  Lightbar(){};
};

struct Armor
{
  
  Color color;                 
  
  
  Lightbar left, right;       
  
  double lightbar_ratio;      

  
  
  cv::Point2f center;       
  cv::Point2f center_norm;  
  
  double confidence;        
  cv::Rect box;             

  
  std::vector<cv::Point2f> points;      
  std::vector<cv::Point2f> net_points;  

  
  
  double ratio;              
  
  double side_ratio;         
  
  double rectangular_error;  

  
  ArmorType type;             
  ArmorName name;             
  ArmorPriority priority;    
  int class_id;               
  
  std::string rfs;            
  cv::Mat pattern;            

  bool duplicated;            

  double yaw_raw;             

  
  Eigen::Vector4d pose;              
  std::vector<Eigen::Vector4d> P_world;  

  
  
  Armor(const Lightbar & left, const Lightbar & right);
  
  
  Armor(
    int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints);
  
  
  Armor(
    int class_id, float confidence, const cv::Rect & box, std::vector<cv::Point2f> armor_keypoints,
    cv::Point2f offset);
  
  
  Armor(
    int color_id, int num_id, float confidence, const cv::Rect & box,
    std::vector<cv::Point2f> armor_keypoints);
  
  
  Armor(
    int color_id, int num_id, float confidence, const cv::Rect & box,
    std::vector<cv::Point2f> armor_keypoints, cv::Point2f offset);

  
  
  template <typename PointType>
  static inline std::vector<PointType> buildObjectPoints(
    const double & w, const double & h) noexcept
  {
    return {
      PointType(0, w / 2, h / 2), PointType(0, -w / 2, h / 2), PointType(0, -w / 2, -h / 2),
      PointType(0, w / 2, -h / 2)};
  }
};

}  

#endif  
