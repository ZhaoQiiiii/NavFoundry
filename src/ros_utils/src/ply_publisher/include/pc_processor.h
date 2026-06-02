#ifndef _PC_PROCESSOR_H
#define _PC_PROCESSOR_H

#include <Eigen/Dense>
#include <memory>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <string>

using PointT = pcl::PointXYZ;
using PointCloudPtr = pcl::PointCloud<PointT>::Ptr;

class PCProcessor {
  public:
    PCProcessor() = default;

    bool loadPLY(const std::string &ply_path);
    void setLeafSize(float lx, float ly, float lz);
    void setDownsampleEnabled(bool enabled) {
        enable_downsample_ = enabled;
    }
    bool process();
    PointCloudPtr getProcessedCloud() const;

  private:
    PointCloudPtr cloud_raw_{new pcl::PointCloud<PointT>};
    PointCloudPtr cloud_proc_{new pcl::PointCloud<PointT>};

    float leaf_x_ = 0.01f, leaf_y_ = 0.01f, leaf_z_ = 0.01f;
    bool enable_downsample_ = true;
};

#endif
