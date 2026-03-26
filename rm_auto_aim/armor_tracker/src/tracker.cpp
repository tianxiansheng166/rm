#include "armor_tracker/tracker.hpp"
#include <rm_common/utils/rm_tools.hpp>
#include <armadillo>
#include <cmath>

#define PI (3.1415926)
using namespace std;

Tracker::Tracker() : 
  ekf(11),                    
  tracker_state(DETECTING),  
  first_tracked_armor(Armor()),   
  is_converged_(false)           
{
  
  s2qxyz_min_ = 0.3;         
  s2qxyz_max_ = 16.7;        
  s2qyaw_min_ = 0.003;       
  s2qyaw_max_ = 0.45;        
  
  
  r_meas_pitch_ = 0.06;       
  r_meas_yaw_ = 0.015;        
  r_meas_dist_ = 0.2;         
  r_armor_yaw_ = 0.01;        
  
  
  max_match_distance_ = 3.5;  
  max_angle_error_ = M_PI / 6;
  
  
  detect_count_ = 0;          
  lost_count = 0;             
  unmatched_count = 0;        
  
  
  tracked_armors_num = ArmorsNum::NORMAL_4;    
  
  
  target_state << 0.0, 0.0, 0.0,     
                  0.0, 0.0, 0.0,     
                  0.0, 0.0;          
  
  
  target_state_cov = ekf.Q * 10;   
  
  
  RCLCPP_INFO(rclcpp::get_logger("armor_tracker"), "Tracker initialized");
}

void Tracker::setProcessNoise(double s2qxyz, double s2qyaw) {
  s2qxyz_min_ = std::max(0.3, s2qxyz);      
  s2qxyz_max_ = std::min(16.7, s2qxyz);      
  s2qyaw_min_ = std::max(0.003, s2qyaw);     
  s2qyaw_max_ = std::min(0.45, s2qyaw);      
  
  RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Process noise set: xyz=%.1f, yaw=%.3f", 
    s2qxyz_min_, s2qyaw_min_);
}

void Tracker::setMeasurementNoise(double r_pitch, double r_yaw, double r_dist, double r_armor_yaw) {
  r_meas_pitch_ = std::max(0.05, std::min(0.1, r_pitch));   
  r_meas_yaw_ = std::max(0.005, std::min(0.05, r_yaw));     
  r_meas_dist_ = std::max(0.1, std::min(0.6, r_dist));      
  r_armor_yaw_ = std::max(0.001, std::min(0.05, r_armor_yaw)); 
  
  RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Measurement noise set: pitch=%.3f, yaw=%.3f, dist=%.1f, armor_yaw=%.3f", 
    r_meas_pitch_, r_meas_yaw_, r_meas_dist_, r_armor_yaw_);
}

void Tracker::update(const Armor & a) {
  
  double current_time = a.header.stamp.to_sec();
  
  
  if (first_tracked_armor.number.empty()) {        
    
    first_tracked_armor = a;
    
    
    double x_center = a.pose.position.x - a.image_center_x;
    double y_center = a.pose.position.y - a.image_center_y;
    double z_center = a.pose.position.z - a.image_center_z;
    first_tracked_armor.distance_to_image_center = sqrt(x_center*x_center + y_center*y_center + z_center*z_center);
    
    
    double dx = a.pose.position.x - a.image_center_x;
    double dz = a.pose.position.z - a.image_center_z;
    first_tracked_armor.pitch_rad = atan2(dx, dz);     
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "First tracked armor initialized: number=%s", 
      first_tracked_armor.number.c_str());
    
    
    tracked_id = a.number;                          
    
    return;   
  }
  
  
  double dt = current_time - first_tracked_armor.header.stamp.to_sec();
  
  
  auto predicted_position = getArmorPositionFromState(ekf.x);
  
  RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "EKF predict");
  
  bool matched = false;          
  target_state = ekf.x;          
  
  
  if (tracker_state == CHANGE_TARGET) {
    diff_count += 1;
    
    auto p = a.pose.position;
    Eigen::Vector3d position_vec(p.x, p.y, p.z);
    
    double position_diff = (predicted_position - position_vec).norm(); 
    
    if (position_diff < max_match_distance_ && position_diff < diff_min_position_diff) {      
      diff_first_tracked_armor = a;        
      tracked_id = a.number;               
      
      target_state[0] = position_vec(0);   
      target_state[1] = 0.0;               
      target_state[2] = position_vec(1);   
      target_state[3] = 0.0;               
      target_state[4] = position_vec(2);   
      target_state[5] = 0.0;               
      target_state[6] = orientationToYaw(a.pose.orientation);    
      target_state[7] = 0.0;               
      
      auto xyza_new = Pos2Polar(a);
      target_state[8] = std::max(0.12, std::min(xyza_new[1], 0.4));   
      
      target_state_cov = ekf.Q * 50;       
      
      tracker_state = DETECTING;            
      RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Init!");
      
      return;   
    }
  } else if (a.number != tracked_id && matched) {     
    lost_count += 1;
    
    if (first_tracked_armor.distance_to_image_center < 2.0) {   
      RCLCPP_WARN(rclcpp::get_logger("armor_tracker"), "Armor ID mismatch! Current: %d, Tracked: %d!", 
        a.number.c_str(), tracked_id);
    }
  }
  
  
  if (a.armors != nullptr && !a.armors->armors.empty()) {
    
    
    for (const auto & armor : a.armors->armors) {      
    
      if (armor.number == tracked_id) {
        
        
        outpostCompare(armor);       
        
        auto yaw = orientationToYaw(armor.pose.orientation);  
        
        
        for (int i = 0; i < 3 && i < tracked_armors_num; i++) {
          const auto & xyza = getArmorsPositionFromState(ekf.x)[i];   
      
          
          auto armor_ypd = Pos2Polar(armor);  
          Eigen::Vector3d ypd = rm_tools::xyz2ypd(xyza.head(3));
          
          auto angle_error =
            std::abs(rm_tools::limit_rad(yaw - xyza[3])) +   
            std::abs(rm_tools::limit_rad(armor_ypd[0] - ypd[0]));
          
          
          if (std::abs(angle_error) < std::abs(min_angle_error)) {
            id = i;
            min_angle_error = angle_error;
            
            
            auto measured_yaw = orientationToYaw(armor.pose.orientation);
            measurement << xyza[0], xyza[1], xyza[2], measured_yaw;
            
            matched = true;          
            break;   
          }
        }
      } else if (a.armors->armors.size() > 1) {    
        unmatched_count += 1;         
      
        lost_count = 0;               
        
        RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Armors: %zu, Tracked ID: %d", 
          a.armors->armors.size(), tracked_id);
      }
    }   
  } else {
    RCLCPP_WARN(rclcpp::get_logger("armor_tracker"), "No armors detected in message!");
  }
  
  
  if (matched) {     
    matched = true;
    
    
    auto xyza = Pos2Polar(first_tracked_armor);   
    target_state[8] = std::max(0.12, std::min(xyza[1], 0.4));   
      
    double distance = first_tracked_armor.distance_to_image_center;
    
    ekf.set_process_noise(
      rm_tools::limit_pos(distance, s2qxyz_min_, s2qxyz_max_),
      rm_tools::limit_pos(distance, s2qxyz_min_, s2qxyz_max_),
      std::abs(orientationToYaw(first_tracked_armor.pose.orientation)),
      rm_tools::limit_pos(distance, s2qyaw_min_, s2qyaw_max_),
      rm_tools::limit_rad(std::abs(measurement[3]),0.01, 0.02),
      rm_tools::limit_rad(1, 0.001, 0.01));
      
    
    auto h = h_jacobian(target_state, id + 2);   
    auto meas_noise = Eigen::Matrix<double, -1, -1>::Identity();
    
    
    meas_noise(0, 0) = r_meas_pitch_;            
    meas_noise(1, 1) = r_armor_yaw_;             
    meas_noise(2, 2) = r_meas_dist_;             
      
    ekf.set_measure_noise(meas_noise);
      
    
    ekf.update(measurement);     
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "EKF update: matched!");
    
    
    detect_count_ = 0;           
    unmatched_count = 0;         
      
    tracker_state = TRACKING;    
    
  } else if (tracker_state == DETECTING && first_tracked_armor.armors->armors.size() < tracked_armors_num) {
    
    
    detect_count_ += 1;          
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Detecting: count=%d, thres=%d!", 
      detect_count_, tracking_thres);
      
    if (detect_count_ >= tracking_thres) {
      matched = true;            
      
      
      double distance = first_tracked_armor.distance_to_image_center;
      ekf.set_measure_noise(
        rm_tools::limit_pos(distance, 0.05, 0.1),   
        rm_tools::limit_rad(std::abs(measurement[3]), 0.01, 0.02),
        rm_tools::limit_pos(distance, 0.1, 0.5),    
        rm_tools::limit_rad(1, 0.001, 0.01));
      
      ekf.update(measurement);     
      
      RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Detecting -> Tracking! count=%d", 
        detect_count_);
      
      tracker_state = TRACKING;    
      detect_count_ = 0;           
      unmatched_count = 0;         
      
      is_converged_ = true;        
      
      return;   
    }
    
    tracker_state = DETECTING;     
    return;
  
  } else if (tracker_state == TRACKING) {
    
    
    lost_count += 1;               
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Lost! Count: %d", lost_count);
      
    if (unmatched_count > change_thres) {   
      
      RCLCPP_WARN(rclcpp::get_logger("armor_tracker"), "Need to change target!", unmatched_count);
      
      tracker_state = CHANGE_TARGET;   
      
    } else if (lost_count > lost_thres) {   
    
      RCLCPP_WARN(rclcpp::get_logger("armor_tracker"), "Lost! Count: %d", lost_count);
      
      is_converged_ = ekf.diverged();       
      
      if (!is_converged_) {     
      
        RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Not converged! Resetting lost_count.");
      
        lost_count = 0;         
        unmatched_count = 0;    
      
      } else {     
      
        RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Converged! Resetting state.");
      
        target_state_cov = ekf.Q * 50;   
        
        first_tracked_armor = Armor();    
      
      }
      
    }
    
    return;
  
  } else if (tracker_state == CHANGE_TARGET) {
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Change target!");
    
    
    first_tracked_armor = Armor();       
    tracked_id = "";                     
    
    return;   
    
  } else {
    
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Other state: %d", tracker_state);
    return;   
  }
  
  
  auto xyza_final = Pos2Polar(first_tracked_armor);
  target_state[8] = std::max(0.12, std::min(xyza_final[1], 0.4));
  
  
  if (!is_converged_) {
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Not converged!");
  }
}

Eigen::VectorXd Tracker::predict(const Armor & a, double dt) {
  Eigen::VectorXd state(11);    
  
  
  state.head(3) = first_tracked_armor.pose.position;   
  
  
  state.block<3,1>(3) << 0.0, 0.0, 0.0;   
  
  
  double yaw_pred = orientationToYaw(a.pose.orientation);   
  
  state[6] = yaw_pred;           
  
  
  auto xyza_current = Pos2Polar(a);
  state[8] = xyza_current[1];    
  
  return state;   
}

void Tracker::updateArmorsNum(const Armor & a) {
  if (a.number == "1" || a.number == "2" || a.number == "4" || 
      a.number == "5" || a.number == "7" || a.number == "8" ||
      a.number == "24" || a.number == "25" || a.number == "26" ||
      a.number == "28" || a.number == "29" || a.number == "30" ||
      a.number == "31" || a.number == "33" || a.number == "35" ||
      a.number == "37" || a.number == "38" || a.number == "40") {
    tracked_armors_num = ArmorsNum::NORMAL_4;   
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Armor Num: %d", 4);
  } 
  else if (a.number == "3" || a.number == "17" || a.number == "19" ||
           a.number == "22" || a.number == "27" || a.number == "32" ||
           a.number == "34" || a.number == "36" || a.number == "39" ||
           a.number == "41" || a.number == "42" || a.number == "43" ||
           a.number == "44" || a.number == "45" || a.number == "46" ||
           a.number == "47" || a.number == "48" || a.number == "49" ||
           a.number == "50" || a.number == "51" || a.number == "52" ||
           a.number == "53" || a.number == "54" || a.number == "55" ||
           a.number == "56" || a.number == "57" || a.number == "58" ||
           a.number == "59" || a.number == "60" || a.number == "61" ||
           a number == "62" || a.number == "63" || a.number == "64" ||
           a.number == "65" || a.number == "66" || a.number == "67" ||
           a.number == "68" || a.number == "69" || a.number == "70" ||
           a.number == "71" || a.number == "72" || a.number == "73" ||
           a.number == "74" || a.number == "75" || a.number == "76" ||
           a.number == "77" || a.number == "78" || a.number == "79" ||
           a.number == "80" || a.number == "81" || a.number == "82" ||
           a.number == "83" || a.number == "84" || a.number == "85" ||
           a.number == "86" || a.number == "87" || a.number == "88" ||
           a.number == "89" || a.number == "90" || a.number == "91" ||
           a.number == "92" || a.number == "93" || a.number == "94" ||
           a.number == "95" || a.number == "96" || a.number == "97" ||
           a.number == "98" || a.number == "99" || a.number == "100") {
    tracked_armors_num = ArmorsNum::BALANCE_2;  
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Armor Num: %d", 2);
  } 
  else if (a.number == "6" || a.number == "18" || a.number == "20" ||
           a.number == "21" || a.number == "23") {
    tracked_armors_num = ArmorsNum::OUTPOST_3;  
    RCLCPP_DEBUG(rclcpp::get_logger("armor_tracker"), "Armor Num: %d", 3);
  } 
}
