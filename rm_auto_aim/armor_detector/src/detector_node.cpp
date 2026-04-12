#include <cv_bridge/cv_bridge.h>
#include <rmw/qos_profiles.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/convert.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <chrono>
#include <image_transport/image_transport.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/duration.hpp>
#include <rclcpp/qos.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "armor_detector/armor.hpp"
#include "armor_detector/detector_node.hpp"
#include "armor_detector/traditional/detector.hpp"
#include "rm_tools/math.hpp"

namespace rm_auto_aim
{

Lightbar convertLight(const traditional::Light & traditional_light)
{
  Lightbar lightbar;
  
  
  lightbar.color = static_cast<Color>(traditional_light.color);
  
  
  lightbar.center = traditional_light.center;
  lightbar.top = traditional_light.top;
  lightbar.bottom = traditional_light.bottom;
  lightbar.top2bottom = lightbar.bottom - lightbar.top;
  
  
  lightbar.angle = traditional_light.tilt_angle * CV_PI / 180.0;
  lightbar.angle_error = std::abs(lightbar.angle);
  
  
  lightbar.length = traditional_light.length;
  lightbar.width = traditional_light.width;
  lightbar.ratio = lightbar.length / lightbar.width;
  
  
  
  cv::RotatedRect rotated_rect(traditional_light.center, cv::Size2f(traditional_light.width, traditional_light.length), traditional_light.tilt_angle);
  lightbar.rotated_rect = rotated_rect;
  
  
  std::vector<cv::Point> contour;
  cv::Point2f vertices[4];
  rotated_rect.points(vertices);
  for (int i = 0; i < 4; ++i) {
    contour.push_back(cv::Point(static_cast<int>(vertices[i].x), static_cast<int>(vertices[i].y)));
  }
  lightbar.contour = contour;
  
  return lightbar;
}

Armor convertArmor(const traditional::Armor & traditional_armor)
{
  
  Lightbar left = convertLight(traditional_armor.left_light);
  Lightbar right = convertLight(traditional_armor.right_light);
  
  
  Armor armor(left, right);
  
  
  if (traditional_armor.type == traditional::ArmorType::SMALL) {
    armor.type = small;
  } else if (traditional_armor.type == traditional::ArmorType::LARGE) {
    armor.type = big;
  }
  
  
  armor.confidence = traditional_armor.confidence;
  
  
  armor.rfs = traditional_armor.classfication_result;
  
  
  armor.color = static_cast<Color>(traditional_armor.left_light.color);
  
  return armor;
}
}

namespace rm_auto_aim
{

ArmorDetectorNode::ArmorDetectorNode(const rclcpp::NodeOptions & options)
: Node("armor_detector", options)
{
  
  frame_id = 0;
  frame_id_ = "camera_optical_frame";
  
  
  
  
  
  detect_mode = this->declare_parameter("detect_mode", 0);
  RCLCPP_INFO(this->get_logger(), "Starting DetectorNode!");

  
  
  cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
    "/camera_info", rclcpp::SensorDataQoS(),
    [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info) {
      
      cam_center_ = cv::Point2f(camera_info->k[2], camera_info->k[5]);
      
      cam_info_ = std::make_shared<sensor_msgs::msg::CameraInfo>(*camera_info);
      
      armor_pose_estimator_ = std::make_unique<ArmorPoseEstimator>(cam_info_);
      
      armor_pose_estimator_->is_optimize_yaw = this->declare_parameter("is_optimize_yaw", true);
      armor_pose_estimator_->is_use_plus_pnp = this->declare_parameter("is_use_plus_pnp", true);
      armor_pose_estimator_->is_use_ternary = this->declare_parameter("is_use_ternary", true);
      
      cam_info_sub_.reset();
    });
    
  
  img_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
    "/image_raw", rclcpp::SensorDataQoS(),
    std::bind(&ArmorDetectorNode::imageCallback, this, std::placeholders::_1));
    
  
  if (detect_mode != 2) {
    initDetector();
  }
  
  
  if (detect_mode == 1) {
    detect_thread_running_ = true;
    detect_thread_ = std::thread(&ArmorDetectorNode::async_yolo_loop, this);
  } 
  
  else if (detect_mode == 2) {
    init_pool();
    process_thread_ = std::thread(&ArmorDetectorNode::yolo_pool_loop, this);
  }
  

  
  armors_pub_ = this->create_publisher<auto_aim_interfaces::msg::Armors>(
    "/detector/armors", rclcpp::SensorDataQoS());

  
  odom_frame_ = this->declare_parameter("target_frame", "odom");
  imu_to_camera_ = Eigen::Matrix3d::Identity();

  
  is_aim_task_ = true;
  task_sub_ = this->create_subscription<std_msgs::msg::String>(
    "/task_mode", 10, std::bind(&ArmorDetectorNode::taskCallback, this, std::placeholders::_1));
    
  
  
  armor_marker_.ns = "armors";
  armor_marker_.action = visualization_msgs::msg::Marker::ADD;
  armor_marker_.type = visualization_msgs::msg::Marker::CUBE;
  armor_marker_.scale.x = 0.05;   
  armor_marker_.scale.z = 0.125;  
  armor_marker_.color.a = 1.0;    
  armor_marker_.color.g = 0.5;    
  armor_marker_.color.b = 1.0;    
  armor_marker_.lifetime = rclcpp::Duration::from_seconds(0.1);

  
  text_marker_.ns = "classification";
  text_marker_.action = visualization_msgs::msg::Marker::ADD;
  text_marker_.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
  text_marker_.scale.z = 0.1;    
  text_marker_.color.a = 1.0;    
  text_marker_.color.r = 1.0;    
  text_marker_.color.g = 1.0;    
  text_marker_.color.b = 1.0;    
  text_marker_.lifetime = rclcpp::Duration::from_seconds(0.1);

  
  marker_pub_ =
    this->create_publisher<visualization_msgs::msg::MarkerArray>("/detector/marker", 10);

  
  debug_ = this->declare_parameter("debug", true);
  if (debug_) {
    createDebugPublishers();
  }

  
  debug_param_sub_ = std::make_shared<rclcpp::ParameterEventHandler>(this);
  debug_cb_handle_ =
    debug_param_sub_->add_parameter_callback("debug", [this](const rclcpp::Parameter & p) {
      debug_ = p.as_bool();
      debug_ ? createDebugPublishers() : destroyDebugPublishers();
    });
  
  
  tf2_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
  auto timer_interface = std::make_shared<tf2_ros::CreateTimerROS>(
    this->get_node_base_interface(), this->get_node_timers_interface());
  tf2_buffer_->setCreateTimerInterface(timer_interface);
  tf2_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf2_buffer_);
}

ArmorDetectorNode::~ArmorDetectorNode()
{
  detect_thread_running_ = false;
  if (detect_thread_.joinable()) {
    detect_thread_.join();
  }

  if (process_thread_.joinable()) {
    process_thread_.join();
  }
}

void ArmorDetectorNode::taskCallback(const std_msgs::msg::String::SharedPtr task_msg)
{
  std::string task_mode = task_msg->data;
  is_aim_task_ = task_mode == "aim" || task_mode == "auto";
}

void ArmorDetectorNode::async_yolo_loop()
{
  
  
  while (detect_thread_running_ && rclcpp::ok() && yolo_ != nullptr && is_aim_task_) {
    
    auto result = yolo_->debug_pop();
    auto [debug_img, armors, time] = std::move(result);
    
    
    if (use_traditional) {
      for (auto & armor : armors) {
        detector_->traditional_correct(armor, debug_img);
      }
    }
    
    
    std_msgs::msg::Header header;
    header.stamp = rclcpp::Time(time);
    header.frame_id = frame_id_;
    
    
    auto t = (this->now()).seconds() * 1000.0;
    auto time_ms = time / 1e6;
    auto latency = t - time_ms;

    RCLCPP_DEBUG(this->get_logger(), "async detect latency: %f", latency);

    
    if (detector_ == nullptr) continue;
    detector_->result_img = detector_->draw_result(armors, debug_img, latency);

    
    if (debug_) {
      
      result_img_pub_.publish(
        cv_bridge::CvImage(header, "rgb8", detector_->result_img).toImageMsg());
      
      auto all_binary_img = detector_->get_all_binary_img(armors);
      binary_img_pub_.publish(cv_bridge::CvImage(header, "mono8", all_binary_img).toImageMsg());
    }

    
    if (armor_pose_estimator_ != nullptr) {
      armors_msg_.header = header;

      
      
      armors.erase(
        std::remove_if(
          armors.begin(), armors.end(),
          [this](const Armor & armor) { return static_cast<int>(armor.color) != detect_color; }),
        armors.end());
      
      
      try {
        rclcpp::Time target_time = header.stamp;
        
        auto camera2odom = tf2_buffer_->lookupTransform(
          odom_frame_, header.frame_id, target_time, rclcpp::Duration::from_seconds(0.01));

        
        auto msg_q = camera2odom.transform.rotation;
        tf2::Quaternion tf_q;
        tf2::fromMsg(msg_q, tf_q);
        
        tf2::Matrix3x3 tf2_matrix(tf_q);
        
        imu_to_camera_ << tf2_matrix.getRow(0)[0], tf2_matrix.getRow(0)[1], tf2_matrix.getRow(0)[2],
          tf2_matrix.getRow(1)[0], tf2_matrix.getRow(1)[1], tf2_matrix.getRow(1)[2],
          tf2_matrix.getRow(2)[0], tf2_matrix.getRow(2)[1], tf2_matrix.getRow(2)[2];
      } catch (const tf2::TransformException & ex) {
        
        RCLCPP_WARN(this->get_logger(), "TF Error: %s", ex.what());
        continue;
      }
      
      
      armors_msg_.armors = armor_pose_estimator_->extractArmorPoses(armors, imu_to_camera_);

      
      if (debug_) {
        marker_array_.markers.clear();
        armor_marker_.id = 0;
        text_marker_.id = 0;
        armor_marker_.header = text_marker_.header = armors_msg_.header;
        
        
        for (const auto & armor : armors_msg_.armors) {
          
          armor_marker_.scale.y = armor.type == std::string("small") ? 0.135 : 0.23;
          armor_marker_.pose = armor.pose;
          armor_marker_.id++;
          
          
          text_marker_.pose.position = armor.pose.position;
          text_marker_.id++;
          text_marker_.pose.position.y -= 0.1;  
          text_marker_.text = armor.number;  
          
          
          marker_array_.markers.emplace_back(armor_marker_);
          marker_array_.markers.emplace_back(text_marker_);
        }
        
        publishMarkers();
      }

      
      armors_pub_->publish(armors_msg_);
    }
  }
}

void ArmorDetectorNode::yolo_pool_loop()
{
  
  
  while (rclcpp::ok() && is_aim_task_) {
    Frame process_frame;
    {
      
      Frame process_frame = frame_queue.dequeue();
      auto img = process_frame.img;
      auto armors = process_frame.armors;
      auto t = process_frame.t;
      
      
      std_msgs::msg::Header header;
      header.stamp = rclcpp::Time(t);
      header.frame_id = frame_id_;
      
      
      if (use_traditional) {
        for (auto & armor : armors) detector_->traditional_correct(armor, img);
      }
      
      
      auto timestamp = rclcpp::Time(t);
      auto end = this->get_clock()->now();
      double latency = (end.seconds() - timestamp.seconds()) * 1000.0;

      
      if (debug_) {
        detector_->result_img = detector_->draw_result(armors, img, latency);
        result_img_pub_.publish(
          cv_bridge::CvImage(header, "rgb8", detector_->result_img).toImageMsg());
        auto all_binary_img = detector_->get_all_binary_img(armors);
        binary_img_pub_.publish(cv_bridge::CvImage(header, "mono8", all_binary_img).toImageMsg());
      }

      
      if (armor_pose_estimator_ != nullptr) {
        armors_msg_.header = header;
        
        
        armors.erase(
          std::remove_if(
            armors.begin(), armors.end(),
            [this](const Armor & armor) { return static_cast<int>(armor.color) != detect_color; }),
          armors.end());

        
        try {
          rclcpp::Time target_time = header.stamp;
          
          auto camera2odom = tf2_buffer_->lookupTransform(
            odom_frame_, header.frame_id, target_time, rclcpp::Duration::from_seconds(0.01));

          
          auto msg_q = camera2odom.transform.rotation;
          tf2::Quaternion tf_q;
          tf2::fromMsg(msg_q, tf_q);
          
          tf2::Matrix3x3 tf2_matrix(tf_q);
          
          imu_to_camera_ << tf2_matrix.getRow(0)[0], tf2_matrix.getRow(0)[1],
            tf2_matrix.getRow(0)[2], tf2_matrix.getRow(1)[0], tf2_matrix.getRow(1)[1],
            tf2_matrix.getRow(1)[2], tf2_matrix.getRow(2)[0], tf2_matrix.getRow(2)[1],
            tf2_matrix.getRow(2)[2];
        } catch (const tf2::TransformException & ex) {
          
          RCLCPP_WARN(this->get_logger(), "TF Error: %s", ex.what());
          continue;
        }
        
        
        auto x1 = std::chrono::high_resolution_clock::now();
        
        armors_msg_.armors = armor_pose_estimator_->extractArmorPoses(armors, imu_to_camera_);
        
        auto x2 = std::chrono::high_resolution_clock::now();
        
        auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(x2 - x1);
        

        
        if (debug_) {
          marker_array_.markers.clear();
          armor_marker_.id = 0;
          text_marker_.id = 0;
          armor_marker_.header = text_marker_.header = armors_msg_.header;

          
          for (const auto & armor : armors_msg_.armors) {
            
            armor_marker_.scale.y = armor.type == std::string("small") ? 0.135 : 0.23;
            armor_marker_.pose = armor.pose;
            armor_marker_.id++;
            
            
            text_marker_.pose.position = armor.pose.position;
            text_marker_.id++;
            text_marker_.pose.position.y -= 0.1;  
            text_marker_.text = armor.number;  
            
            
            marker_array_.markers.emplace_back(armor_marker_);
            marker_array_.markers.emplace_back(text_marker_);
          }
          
          publishMarkers();
        }

        
        armors_pub_->publish(armors_msg_);
      }
    }
  }
}

void ArmorDetectorNode::imageCallback(const sensor_msgs::msg::Image::ConstSharedPtr img_msg)
{
  
  
  if (is_aim_task_) {
    RCLCPP_DEBUG(this->get_logger(), "it is aim task");
    
    auto img = cv_bridge::toCvShare(img_msg, "rgb8")->image;
    
    auto timestamp = rclcpp::Time(img_msg->header.stamp);
    int64_t t = timestamp.nanoseconds();
    
    auto end = this->get_clock()->now();
    double latency = (end.seconds() - timestamp.seconds()) * 1000.0;
    RCLCPP_DEBUG(this->get_logger(), "imagecallback latency: %f", latency);

    
  
  if (detect_mode == 0)
    single_yolo_process(img, t);
  
  else if (detect_mode == 1 && yolo_ != nullptr)
    yolo_->push(img, timestamp.nanoseconds());
  
  else if (detect_mode == 2)
    yolo_pool_process(img, t);
  
  else if (detect_mode == 3)
    traditional_process(img, t);
  }
}

void ArmorDetectorNode::single_yolo_process(const cv::Mat & img, int64_t t)
{
  
  
  std::vector<Armor> armors;
  
  armors = yolo_->detect(img);
  
  
  std_msgs::msg::Header header;
  header.stamp = rclcpp::Time(t);
  header.frame_id = frame_id_;
  
  
  if (use_traditional) {
    for (auto & armor : armors) detector_->traditional_correct(armor, img);
  }
  
  
  auto timestamp = rclcpp::Time(t);
  auto end = this->get_clock()->now();
  double latency = (end.seconds() - timestamp.seconds()) * 1000.0;
  RCLCPP_DEBUG(this->get_logger(), "single yolo detect latency: %f", latency);
  
  
  if (debug_) {
    detector_->result_img = detector_->draw_result(armors, img, latency);
    result_img_pub_.publish(cv_bridge::CvImage(header, "rgb8", detector_->result_img).toImageMsg());
    auto all_binary_img = detector_->get_all_binary_img(armors);
    binary_img_pub_.publish(cv_bridge::CvImage(header, "mono8", all_binary_img).toImageMsg());
  }

  
  if (armor_pose_estimator_ != nullptr) {
    armors_msg_.header = header;
    
    
    armors.erase(
      std::remove_if(armors.begin(), armors.end(), [this](const Armor& armor) {
          return static_cast<int>(armor.color) != detect_color;}),
          armors.end()
    );

    
    try {
      rclcpp::Time target_time = header.stamp;
      
      auto camera2odom = tf2_buffer_->lookupTransform(
        odom_frame_, header.frame_id, target_time, rclcpp::Duration::from_seconds(0.01));

      
      auto msg_q = camera2odom.transform.rotation;
      tf2::Quaternion tf_q;
      tf2::fromMsg(msg_q, tf_q);
      
      tf2::Matrix3x3 tf2_matrix(tf_q);
      
      imu_to_camera_ << tf2_matrix.getRow(0)[0], tf2_matrix.getRow(0)[1], tf2_matrix.getRow(0)[2],
        tf2_matrix.getRow(1)[0], tf2_matrix.getRow(1)[1], tf2_matrix.getRow(1)[2],
        tf2_matrix.getRow(2)[0], tf2_matrix.getRow(2)[1], tf2_matrix.getRow(2)[2];
    } catch (const tf2::TransformException & ex) {
      
      RCLCPP_WARN(this->get_logger(), "TF Error: %s", ex.what());
    }
    
    
    auto x1 = std::chrono::high_resolution_clock::now();
    
    armors_msg_.armors = armor_pose_estimator_->extractArmorPoses(armors, imu_to_camera_);
    
    auto x2 = std::chrono::high_resolution_clock::now();
    
    auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(x2 - x1);
    

    
    if (debug_) {
      marker_array_.markers.clear();
      armor_marker_.id = 0;
      text_marker_.id = 0;
      armor_marker_.header = text_marker_.header = armors_msg_.header;

      
      for (const auto & armor : armors_msg_.armors) {
        
        armor_marker_.scale.y = armor.type == std::string("small") ? 0.135 : 0.23;
        armor_marker_.pose = armor.pose;
        armor_marker_.id++;
        
        
        text_marker_.pose.position = armor.pose.position;
        text_marker_.id++;
        text_marker_.pose.position.y -= 0.1;  
        text_marker_.text = armor.number;  
        
        
        marker_array_.markers.emplace_back(armor_marker_);
        marker_array_.markers.emplace_back(text_marker_);
      }
      
      publishMarkers();
    }

    
    armors_pub_->publish(armors_msg_);
  }
}
void ArmorDetectorNode::yolo_pool_process(const cv::Mat & img, int64_t t)
{
  
  
  
  
  cv::Mat img_clone = img.clone();
  
  int current_frame_id = frame_id.fetch_add(1, std::memory_order_relaxed);
  

  
  thread_pool_->enqueue([this, img_clone = std::move(img_clone), current_frame_id, t] {
    int yolo_id = -1;
    
    {
      std::lock_guard<std::mutex> lock(yolo_mutex_);
      for (int i = 0; i < num_yolo_thread; i++) {
        if (!yolo_used[i]) {
          yolo_used[i] = true;
          yolo_id = i;
          break;
        }
      }
    }
    
    
    if (yolo_id != -1) {
      
      Frame frame{current_frame_id, img_clone, t};
      
      if (!img_clone.empty()) {
        
        frame.armors = yolos[yolo_id]->detect(frame.img);
        
        frame_queue.enqueue(frame);
      } else
        std::cout << "the img is empty" << std::endl;
      
      {
        std::lock_guard<std::mutex> lock(yolo_mutex_);
        yolo_used[yolo_id] = false;
      }
    } else
      
      RCLCPP_WARN(this->get_logger(), "YOLO Pool is full!");
  });
}

void ArmorDetectorNode::traditional_process(const cv::Mat & img, int64_t t)
{
  
  
  std::vector<Armor> armors;
  
  
  if (traditional_detector_ != nullptr) {
    auto traditional_armors = traditional_detector_->detect(img);
    
    
    for (const auto & traditional_armor : traditional_armors) {
      armors.push_back(convertArmor(traditional_armor));
    }
  }
  
  
  std_msgs::msg::Header header;
  header.stamp = rclcpp::Time(t);
  header.frame_id = frame_id_;
  
  
  auto timestamp = rclcpp::Time(t);
  auto end = this->get_clock()->now();
  double latency = (end.seconds() - timestamp.seconds()) * 1000.0;
  RCLCPP_DEBUG(this->get_logger(), "traditional detect latency: %f", latency);
  
  
  if (debug_ && traditional_detector_ != nullptr) {
    cv::Mat result_img = img.clone();
    traditional_detector_->drawResults(result_img);
    result_img_pub_.publish(cv_bridge::CvImage(header, "rgb8", result_img).toImageMsg());
    
    // 发布二值化图像
    auto binary_img = traditional_detector_->getBinaryImage();
    binary_img_pub_.publish(cv_bridge::CvImage(header, "mono8", binary_img).toImageMsg());
  }

  
  if (armor_pose_estimator_ != nullptr) {
    armors_msg_.header = header;
    
    
    armors.erase(
      std::remove_if(armors.begin(), armors.end(), [this](const Armor& armor) {
          return static_cast<int>(armor.color) != detect_color;}),
          armors.end()
    );

    
    try {
      rclcpp::Time target_time = header.stamp;
      
      auto camera2odom = tf2_buffer_->lookupTransform(
        odom_frame_, header.frame_id, target_time, rclcpp::Duration::from_seconds(0.01));

      
      auto msg_q = camera2odom.transform.rotation;
      tf2::Quaternion tf_q;
      tf2::fromMsg(msg_q, tf_q);
      
      tf2::Matrix3x3 tf2_matrix(tf_q);
      
      imu_to_camera_ << tf2_matrix.getRow(0)[0], tf2_matrix.getRow(0)[1], tf2_matrix.getRow(0)[2],
        tf2_matrix.getRow(1)[0], tf2_matrix.getRow(1)[1], tf2_matrix.getRow(1)[2],
        tf2_matrix.getRow(2)[0], tf2_matrix.getRow(2)[1], tf2_matrix.getRow(2)[2];
    } catch (const tf2::TransformException & ex) {
      
      RCLCPP_WARN(this->get_logger(), "TF Error: %s", ex.what());
    }
    
    
    auto x1 = std::chrono::high_resolution_clock::now();
    
    armors_msg_.armors = armor_pose_estimator_->extractArmorPoses(armors, imu_to_camera_);
    
    auto x2 = std::chrono::high_resolution_clock::now();
    
    auto total_time = std::chrono::duration_cast<std::chrono::microseconds>(x2 - x1);

    
    if (debug_) {
      marker_array_.markers.clear();
      armor_marker_.id = 0;
      text_marker_.id = 0;
      armor_marker_.header = text_marker_.header = armors_msg_.header;

      
      for (const auto & armor : armors_msg_.armors) {
        
        armor_marker_.scale.y = armor.type == std::string("small") ? 0.135 : 0.23;
        armor_marker_.pose = armor.pose;
        armor_marker_.id++;
        
        
        text_marker_.pose.position = armor.pose.position;
        text_marker_.id++;
        text_marker_.pose.position.y -= 0.1;  
        text_marker_.text = armor.number;  
        
        
        marker_array_.markers.emplace_back(armor_marker_);
        marker_array_.markers.emplace_back(text_marker_);
      }
      
      publishMarkers();
    }

    
    armors_pub_->publish(armors_msg_);
  }
}
void ArmorDetectorNode::initDetector()
{
  
  
  
  detect_color = declare_parameter("detect_color", 0);
  
  if (detect_mode == 0 || detect_mode == 1) {
    
    
    auto pkg_path = ament_index_cpp::get_package_share_directory("armor_detector");
    
    std::string model_name = this->declare_parameter("model_name", "yolov5.xml");
    
    auto model_path = pkg_path + "/models/" + model_name;
    
    std::string device = declare_parameter("device", "CPU");
    
    auto conf_threshold = this->declare_parameter("confidence_threshole", 0.5);
    
    
    yolo_ = nullptr;
    yolo_ = std::make_unique<YOLOV5>(model_path, conf_threshold, device, LATENCY_MODE);
    detector_ = std::make_unique<Detector>();
  
  
  detector_->binary_thres = this->declare_parameter("binary_threshold", 70);           
  use_traditional = this->declare_parameter("use_traditional", true);               
  detector_->max_angle_error_ = this->declare_parameter("max_angle_error", 50);      
  detector_->min_lightbar_ratio_ = this->declare_parameter("min_lightbar_ratio", 1.5); 
  detector_->max_lightbar_ratio_ = this->declare_parameter("max_lightbar_ratio", 20); 
  detector_->min_lightbar_length_ = this->declare_parameter("min_lightbar_length", 20); 
  detector_->tolerate = this->declare_parameter("tolerate", 0.1);                     
  detector_->min_l2l_ratio_ = this->declare_parameter("min_l2l_ratio", 0.7);           
  detector_->use_pca = this->declare_parameter("use_pca", false);                     
  RCLCPP_INFO(this->get_logger(), "Model loaded: %s", model_path.c_str());
  } else if (detect_mode == 3) {
    
    
    int binary_thres = this->declare_parameter("traditional_binary_threshold", 70);           
    
    
    traditional::Detector::LightParams light_params;
    light_params.min_ratio = this->declare_parameter("traditional_min_light_ratio", 0.1);       
    light_params.max_ratio = this->declare_parameter("traditional_max_light_ratio", 0.5);       
    light_params.max_angle = this->declare_parameter("traditional_max_light_angle", 45.0);       
    light_params.min_fill_ratio = this->declare_parameter("traditional_min_light_fill_ratio", 0.5); 
    
    
    traditional::Detector::ArmorParams armor_params;
    armor_params.min_light_ratio = this->declare_parameter("traditional_min_light_length_ratio", 0.8); 
    armor_params.min_small_center_distance = this->declare_parameter("traditional_min_small_armor_distance", 50.0); 
    armor_params.max_small_center_distance = this->declare_parameter("traditional_max_small_armor_distance", 150.0); 
    armor_params.min_large_center_distance = this->declare_parameter("traditional_min_large_armor_distance", 150.0); 
    armor_params.max_large_center_distance = this->declare_parameter("traditional_max_large_armor_distance", 250.0); 
    armor_params.max_angle = this->declare_parameter("traditional_max_armor_angle", 15.0); 
    
    
    traditional_detector_ = std::make_unique<traditional::Detector>(binary_thres, detect_color, light_params, armor_params);
    
    
    auto pkg_path = ament_index_cpp::get_package_share_directory("armor_detector");
    std::string model_path = pkg_path + "/models/mlp.onnx";
    std::string label_path = pkg_path + "/models/label.txt";
    double classifier_threshold = this->declare_parameter("traditional_classifier_threshold", 0.7);
    
    
    traditional_detector_->classifier = std::make_unique<traditional::NumberClassifier>(model_path, label_path, classifier_threshold);
    
    RCLCPP_INFO(this->get_logger(), "Traditional detector initialized with number classifier");
  }
  
  
  
}

void ArmorDetectorNode::init_pool()
{
  
  
  
  auto pkg_path = ament_index_cpp::get_package_share_directory("armor_detector");
  
  std::string model_name = this->declare_parameter("model_name", "yolov5.xml");
  
  auto model_path = pkg_path + "/models/" + model_name;
  
  std::string device = this->declare_parameter("device", "CPU");
  
  num_yolo_thread = this->declare_parameter("num_yolo_thread", 8);
  
  auto conf_threshold = this->declare_parameter("confidence_threshole", 0.7);
  
  
  yolos = create_yolov5s(model_path, num_yolo_thread, conf_threshold, device);
  
  yolo_used.resize(num_yolo_thread, false);
  
  thread_pool_ = std::make_unique<ThreadPool>(num_yolo_thread);
  
  
  detector_ = std::make_unique<Detector>();
  
  
  detect_color = declare_parameter("detect_color", 0);
  
  
  detector_->binary_thres = this->declare_parameter("binary_threshold", 70);           
  detector_->max_angle_error_ = this->declare_parameter("max_angle_error", 50);      
  detector_->min_lightbar_ratio_ = this->declare_parameter("min_lightbar_ratio", 1.5); 
  detector_->max_lightbar_ratio_ = this->declare_parameter("max_lightbar_ratio", 20); 
  detector_->min_lightbar_length_ = this->declare_parameter("min_lightbar_length", 20); 
  detector_->tolerate = this->declare_parameter("tolerate", 0.1);                     
  detector_->min_l2l_ratio_ = this->declare_parameter("min_l2l_ratio", 0.7);           
  detector_->use_pca = this->declare_parameter("use_pca", false);                     
  
  RCLCPP_INFO(this->get_logger(), "Model loaded: %s", model_path.c_str());
}

void ArmorDetectorNode::createDebugPublishers()
{
  
  
  
  
  this->declare_parameter("armor_detector.result_img.jpeg_quality", 50);
  this->declare_parameter("armor_detector.binary_img.jpeg_quality", 50);
  
  
  binary_img_pub_ = image_transport::create_publisher(this, "/detector/binary_img");
  
  result_img_pub_ = image_transport::create_publisher(this, "/detector/result_img");
}

void ArmorDetectorNode::destroyDebugPublishers()
{
  
  
  binary_img_pub_.shutdown();
  result_img_pub_.shutdown();
}

void ArmorDetectorNode::publishMarkers()
{
  
  
  
  using Marker = visualization_msgs::msg::Marker;
  
  
  
  armor_marker_.action = armors_msg_.armors.empty() ? Marker::DELETE : Marker::ADD;
  
  
  marker_array_.markers.emplace_back(armor_marker_);
  
  
  marker_pub_->publish(marker_array_);
}

}  

#include "rclcpp_components/register_node_macro.hpp"

RCLCPP_COMPONENTS_REGISTER_NODE(rm_auto_aim::ArmorDetectorNode)
