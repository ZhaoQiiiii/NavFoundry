#include "sensor_manager.h"
#include <ros/ros.h>

void SensorManager::initParams() {
    ros::NodeHandle nh("~");
    nh.param<std::string>("odom_topic", odom_topic_, "/odom");
    frame_id_ = "world";
}

void SensorManager::odomCallback(const nav_msgs::Odometry::ConstPtr &msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_odom_ = *msg;
    got_odom_ = true;
}

bool SensorManager::hasOdom() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return got_odom_;
}

nav_msgs::Odometry SensorManager::getOdomCopy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_odom_;
}