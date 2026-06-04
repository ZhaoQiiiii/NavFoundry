#include "pc_processor.h"
#include <Eigen/Geometry>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/ply_io.h>
#include <pcl/surface/mls.h>
#include <ros/ros.h>

#include <pcl/features/normal_3d.h>
#include <pcl/point_cloud.h>
#include <pcl/point_representation.h>
#include <pcl/point_types.h>
#include <pcl/surface/poisson.h>


bool PCProcessor::loadPLY(const std::string &ply_path) {
    if (pcl::io::loadPLYFile<PointT>(ply_path, *cloud_raw_) == -1) {
        ROS_ERROR_STREAM("PCProcessor: cannot read PLY: " << ply_path);
        return false;
    }

    ROS_INFO_STREAM("PCProcessor: loaded PLY " << ply_path << " points: " << cloud_raw_->size());
    return true;
}

bool PCProcessor::process() {
    if (!cloud_raw_ || cloud_raw_->empty()) {
        ROS_ERROR("PCProcessor: no raw cloud to process");
        return false;
    }
    
    ROS_INFO_STREAM("PCProcessor: raw points: " << cloud_raw_->size());

    if (enable_downsample_) {
        pcl::VoxelGrid<PointT> sor;
        sor.setInputCloud(cloud_raw_);
        sor.setLeafSize(leaf_x_, leaf_y_, leaf_z_);
        sor.filter(*cloud_proc_);
        ROS_INFO_STREAM("PCProcessor: downsampled points: " << cloud_proc_->size());
    }

    else {
        *cloud_proc_ = *cloud_raw_;
        ROS_INFO_STREAM("PCProcessor: downsample DISABLED, using raw points: " << cloud_proc_->size());
    }

    ROS_INFO_STREAM("PCProcessor: cloud size: " << cloud_proc_->size());
    return true;
}

void PCProcessor::setLeafSize(float lx, float ly, float lz) {
    leaf_x_ = lx;
    leaf_y_ = ly;
    leaf_z_ = lz;
}

PointCloudPtr PCProcessor::getProcessedCloud() const {
    return cloud_proc_;
}
