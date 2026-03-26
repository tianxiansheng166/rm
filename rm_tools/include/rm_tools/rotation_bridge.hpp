#include <Eigen/Geometry>
#include <geometry_msgs/msg/quaternion.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>  

#ifndef CV_PI
#define CV_PI 3.1415926535897932384626433832795
#endif

namespace rm_tools::tf
{

class rot_bridge {
    public:
    
    

        
        rot_bridge(const Eigen::Quaterniond q) { q_ = q; q_.normalize();};
        rot_bridge(const geometry_msgs::msg::Quaternion q);
        rot_bridge(const tf2::Quaternion q);
        rot_bridge(const Eigen::Matrix3d R) { q_ = Eigen::Quaterniond(R); }

        
        rot_bridge(const cv::Mat &R);

        
        rot_bridge(const Eigen::Vector3d eulers, int axis0, int axis1, int axis2, bool extrinsic = false);

        
        
        
        Eigen::Quaterniond quaternion() { return q_; };

        
        geometry_msgs::msg::Quaternion ros_quaternion();

        
        tf2::Quaternion tf2_quaternion();

        
        void rmat(cv::Mat &dst);

        
        Eigen::Matrix3d rmat() { return Eigen::Matrix3d(q_); }
        
        
        void rvec(cv::Mat &dst);

        
        Eigen::Vector3d eulers(int axis0, int axis1, int axis2, bool extrinsic = false);

        
        Eigen::Vector3d eulers_degree(int axis0, int axis1, int axis2, bool extrinsic = false) 
            { return (this->eulers(axis0, axis1, axis2, extrinsic) * (180.0 / CV_PI)); };

    
        void inv() { q_.conjugate(); };
        double limit_rad(double angle);

        Eigen::Vector3d getAxisVector(int axis)
        {
          switch (axis) {
            case 0:
              return Eigen::Vector3d::UnitX();  
            case 1:
              return Eigen::Vector3d::UnitY();  
            case 2:
              return Eigen::Vector3d::UnitZ();  
            default:
              throw std::invalid_argument("Invalid axis index: must be 0 (x), 1 (y), or 2 (z)");
          }
        }

      private:
        Eigen::Quaterniond q_;
};

}  

namespace rm_tools
{
    bool is_valid_rotation_matrix(const cv::Mat & R);
} 
