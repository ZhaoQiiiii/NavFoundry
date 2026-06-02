#ifndef _SENSOR_MANAGER_H
#define _SENSOR_MANAGER_H

#include <mutex>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/CameraInfo.h>
#include <string>

class SensorManager {
  public:
    SensorManager() = default;
    
    void initParams();
    void odomCallback(const nav_msgs::Odometry::ConstPtr &msg);
    bool hasOdom() const;
    nav_msgs::Odometry getOdomCopy() const;

  private:
    mutable std::mutex mutex_;
    nav_msgs::Odometry latest_odom_;
    bool got_odom_ = false;

    std::string odom_topic_ = "/odom";
    std::string frame_id_ = "world";

  public:
    std::string getOdomTopic() const {
        return odom_topic_;
    }

    std::string getFrameId() const {
        return frame_id_;
    }
};

#endif
