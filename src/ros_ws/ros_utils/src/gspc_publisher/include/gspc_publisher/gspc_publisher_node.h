#pragma once

#include <Eigen/Geometry>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <nav_msgs/Odometry.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <ros/ros.h>

namespace gspc_publisher {

using PointT = pcl::PointXYZ;
using PointCloudPtr = pcl::PointCloud<PointT>::Ptr;
using PointCloudConstPtr = pcl::PointCloud<PointT>::ConstPtr;

// 线程安全的 odom 缓存
class SensorManager {
  public:
    void init(ros::NodeHandle &nh);
    void odomCallback(const nav_msgs::Odometry::ConstPtr &msg);
    bool hasOdom() const;
    nav_msgs::Odometry getOdomCopy() const;
    const std::string &getOdomTopic() const {
        return odom_topic_;
    }

  private:
    mutable std::mutex mutex_;
    nav_msgs::Odometry latest_odom_;
    bool got_odom_{false};
    std::string odom_topic_{"/odom"};
};

// 空间分块（用于局部 LiDAR 提取的粗筛）
struct BlockKey {
    int ix, iy, iz;
    bool operator==(const BlockKey &o) const noexcept {
        return ix == o.ix && iy == o.iy && iz == o.iz;
    }
};

struct BlockKeyHash {
    std::size_t operator()(const BlockKey &k) const noexcept {
        std::uint64_t a = static_cast<std::uint32_t>(k.ix);
        std::uint64_t b = static_cast<std::uint32_t>(k.iy);
        std::uint64_t c = static_cast<std::uint32_t>(k.iz);
        std::uint64_t h = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u);
        return static_cast<std::size_t>(h);
    }
};

struct Block {
    Eigen::Vector3f center{Eigen::Vector3f::Zero()};
    float half_diag{0.f};
    std::vector<int> indices;
};

using BlockMap = std::unordered_map<BlockKey, Block, BlockKeyHash>;

// 地面对齐参数（RANSAC 拟合近水平平面，把云对齐到 z=0）
struct GroundAlignParams {
    bool enable{false};
    float ransac_dist{0.02f};
    float eps_deg{45.0f};
    int max_iter{2000};
};

// 自由函数：PLY 加载（可选体素降采样）
bool loadAndDownsamplePLY(const std::string &ply_path, bool enable_downsample, float leaf_size,
                          PointCloudPtr &out_cloud);

// 自由函数：地面对齐（RANSAC + 旋转 + 平移到 z=0）
bool alignGroundToZ0(const PointCloudConstPtr &in_cloud, const GroundAlignParams &p, PointCloudConstPtr &out_cloud,
                     Eigen::Affine3f &T_out);

// 自由函数：基于 block_size 构建空间分块（key = floor(p / block_size)）
void buildBlockMap(const PointCloudConstPtr &cloud, float block_size, BlockMap &out_map);

} // namespace gspc_publisher
