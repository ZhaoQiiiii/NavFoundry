#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>

#include <pcl/filters/random_sample.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>

#include <Eigen/Geometry>

#include <cmath>
#include <unordered_map>
#include <vector>

#include "ground_align.h"
#include "pc_processor.h"
#include "sensor_manager.h"

using PointT = pcl::PointXYZ;


struct BlockKey {
    int ix, iy, iz;
    bool operator==(BlockKey const &o) const {
        return ix == o.ix && iy == o.iy && iz == o.iz;
    }
};

struct BlockKeyHash {
    std::size_t operator()(BlockKey const &k) const noexcept {
        uint64_t a = static_cast<uint32_t>(k.ix);
        uint64_t b = static_cast<uint32_t>(k.iy);
        uint64_t c = static_cast<uint32_t>(k.iz);
        uint64_t h = (a * 73856093u) ^ (b * 19349663u) ^ (c * 83492791u);
        return (size_t)h;
    }
};

struct Block {
    Eigen::Vector3f center;
    float half_diag;
    std::vector<int> indices;
};

int main(int argc, char **argv) {
    ros::init(argc, argv, "ply_publisher_node");
    ros::NodeHandle nh("~");

    //
    // 初始化
    //

    std::string ply_file, point_topic, lidar_topic;
    bool enable_down, lidar_enable, lidar_downsample_enable;
    double point_rate_hz, leaf_size, block_size;
    double lidar_rate_hz, lidar_max_range, lidar_min_range;
    double lidar_hfov_deg, lidar_vfov_up_deg, lidar_vfov_dn_deg, lidar_voxel_size;

    nh.param<std::string>("ply_file", ply_file, "3dgs.ply");

    nh.param<std::string>("topic_name", point_topic, "/ply_points");
    nh.param<double>("point_rate_hz", point_rate_hz, 1.0);
    nh.param<bool>("enable_downsample", enable_down, false);
    nh.param<double>("leaf_size", leaf_size, 0.01);
    nh.param<double>("block_size", block_size, 0.5);

    nh.param<bool>("lidar_enable", lidar_enable, true);
    nh.param<std::string>("lidar_topic", lidar_topic, "/mid360/points");
    nh.param<double>("lidar_rate_hz", lidar_rate_hz, 10.0);
    nh.param<double>("lidar_max_range", lidar_max_range, 8.0);
    nh.param<double>("lidar_min_range", lidar_min_range, 0.05);
    nh.param<double>("lidar_hfov_deg", lidar_hfov_deg, 360.0);
    nh.param<double>("lidar_vfov_up_deg", lidar_vfov_up_deg, 15.0);
    nh.param<double>("lidar_vfov_dn_deg", lidar_vfov_dn_deg, -25.0);
    nh.param<bool>("lidar_downsample_enable", lidar_downsample_enable, false);
    nh.param<double>("lidar_voxel_size", lidar_voxel_size, 0.05);

    // 视角/距离阈值预计算
    const float hfov_rad = static_cast<float>(lidar_hfov_deg * M_PI / 180.0);
    const float vup_rad = static_cast<float>(lidar_vfov_up_deg * M_PI / 180.0);
    const float vdn_rad = static_cast<float>(lidar_vfov_dn_deg * M_PI / 180.0);

    // 加载全局点云
    SensorManager sensor_mgr;
    sensor_mgr.initParams();
    ros::Subscriber odom_sub =
        nh.subscribe<nav_msgs::Odometry>(sensor_mgr.getOdomTopic(), 50, &SensorManager::odomCallback, &sensor_mgr);

    PCProcessor pcproc;
    pcproc.setDownsampleEnabled(enable_down);
    pcproc.setLeafSize((float)leaf_size, (float)leaf_size, (float)leaf_size);

    if (!pcproc.loadPLY(ply_file) || !pcproc.process()) {
        ROS_ERROR("Failed to load/process PLY.");
        return 1;
    }

    pcl::PointCloud<PointT>::ConstPtr cloud = pcproc.getProcessedCloud();
    if (!cloud || cloud->points.empty()) {
        ROS_ERROR("Empty point cloud.");
        return 1;
    }

    // 地面贴合对齐
    pcl::PointCloud<PointT>::ConstPtr cloud_aligned_const;
    Eigen::Affine3f T_align = Eigen::Affine3f::Identity();
    ply_publisher::GroundAlign ground_align;
    ground_align.loadParams(nh);
    ground_align.process(cloud, cloud_aligned_const, T_align);
    auto full_cloud = cloud_aligned_const;

    // 构建空间区块 (Block Map)
    ROS_INFO("Building spatial blocks (block_size = %.3f m)...", block_size);
    std::unordered_map<BlockKey, Block, BlockKeyHash> block_map;
    block_map.reserve(1024);

    const float bs = static_cast<float>(block_size);
    auto idx_of = [&](float v) -> int { return static_cast<int>(std::floor(v / bs)); };

    for (size_t i = 0; i < full_cloud->points.size(); ++i) {
        const auto &p = full_cloud->points[i];
        BlockKey k{idx_of(p.x), idx_of(p.y), idx_of(p.z)};
        auto it = block_map.find(k);
        if (it == block_map.end()) {
            Block blk;
            blk.indices.clear();
            blk.center = Eigen::Vector3f(0, 0, 0);
            blk.half_diag = (std::sqrt(3.0f) * bs) / 2.0f;
            blk.indices.push_back(static_cast<int>(i));
            block_map.emplace(k, std::move(blk));
        } else {
            it->second.indices.push_back(static_cast<int>(i));
        }
    }

    for (auto &kv : block_map) {
        Block &b = kv.second;
        Eigen::Vector3f sum(0, 0, 0);
        for (int idx : b.indices) {
            const auto &pt = full_cloud->points[idx];
            sum += Eigen::Vector3f(pt.x, pt.y, pt.z);
        }
        b.center = sum / static_cast<float>(b.indices.size());
    }
    ROS_INFO("Built %zu spatial blocks (points=%zu).", block_map.size(), full_cloud->points.size());


    // ROS Utils
    ros::Publisher pc_pub = nh.advertise<sensor_msgs::PointCloud2>(point_topic, 1, true);
    ros::Publisher lidar_pub = nh.advertise<sensor_msgs::PointCloud2>(lidar_topic, 1);

    sensor_msgs::PointCloud2 pc2_msg;
    pcl::toROSMsg(*full_cloud, pc2_msg);
    pc2_msg.header.frame_id = "world";

    const ros::Duration point_period(1.0 / std::max(1e-6, point_rate_hz));
    const ros::Duration lidar_period = ros::Duration(1.0 / std::max(1e-3, lidar_rate_hz));
    ros::Time last_point_pub = ros::Time(0), last_lidar_pub = ros::Time(0), last_odom_stamp = ros::Time(0);

    ros::Rate idle(500.0);


    //
    // 主循环
    //

    while (ros::ok()) {
        ros::spinOnce();
        const ros::Time now = ros::Time::now();

        // 1. 发布全局点云
        if ((now - last_point_pub) >= point_period) {
            pc2_msg.header.stamp = now;
            pc_pub.publish(pc2_msg);
            last_point_pub = now;
        }

        if (!sensor_mgr.hasOdom()) {
            ROS_WARN_THROTTLE(5.0, "No odom received yet.");
            idle.sleep();
            continue;
        }

        nav_msgs::Odometry odom = sensor_mgr.getOdomCopy();

        // 2. 发布局部 Lidar 点云
        if (lidar_enable && ((now - last_lidar_pub) >= lidar_period) && (odom.header.stamp != last_odom_stamp)) {
            last_odom_stamp = odom.header.stamp;

            const Eigen::Vector3f t_wb(odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z);
            const Eigen::Quaternionf q_wb(odom.pose.pose.orientation.w, odom.pose.pose.orientation.x,
                                          odom.pose.pose.orientation.y, odom.pose.pose.orientation.z);
            const Eigen::Matrix3f R_bw = q_wb.toRotationMatrix().transpose();

            pcl::PointCloud<PointT>::Ptr lidar_cloud(new pcl::PointCloud<PointT>());
            lidar_cloud->reserve(200000);

            // 基于区块粗裁剪与逐点精细筛选
            for (const auto &kv : block_map) {
                const Block &blk = kv.second;

                // 快速可见性/距离粗判断
                Eigen::Vector3f p_b_center = R_bw * (blk.center - t_wb);
                const float Rxy = std::sqrt(p_b_center.x() * p_b_center.x() + p_b_center.y() * p_b_center.y());
                const float r_center = std::sqrt(Rxy * Rxy + p_b_center.z() * p_b_center.z());

                // 粗距离剔除
                if (r_center - blk.half_diag > static_cast<float>(lidar_max_range))
                    continue;
                if (r_center + blk.half_diag < static_cast<float>(lidar_min_range))
                    continue;

                // 遍历 block 内的点，做精确角域与距离筛选
                for (int idx : blk.indices) {
                    const auto &pw = full_cloud->points[idx];
                    Eigen::Vector3f pb = R_bw * (Eigen::Vector3f(pw.x, pw.y, pw.z) - t_wb);

                    const float x = pb.x(), y = pb.y(), z = pb.z();
                    const float r = std::sqrt(x * x + y * y + z * z);
                    if (r < static_cast<float>(lidar_min_range) || r > static_cast<float>(lidar_max_range))
                        continue;

                    const float az = std::atan2(y, x);
                    const float el = std::atan2(z, std::sqrt(x * x + y * y));

                    // 水平 FOV
                    if (hfov_rad < static_cast<float>(2.0 * M_PI)) {
                        if (std::fabs(az) > 0.5f * hfov_rad)
                            continue;
                    }

                    // 垂直 FOV
                    if (el > vup_rad || el < vdn_rad)
                        continue;

                    // 通过筛选：将世界系坐标直接写入
                    lidar_cloud->push_back(PointT{pw.x, pw.y, pw.z});
                }
            }

            // 局部点云下采样与过滤
            if (lidar_downsample_enable && !lidar_cloud->empty()) {
                pcl::VoxelGrid<PointT> vg;
                vg.setInputCloud(lidar_cloud);
                vg.setLeafSize(lidar_voxel_size, lidar_voxel_size, lidar_voxel_size);
                pcl::PointCloud<PointT>::Ptr filtered(new pcl::PointCloud<PointT>());
                vg.filter(*filtered);
                lidar_cloud.swap(filtered);
            }

            // 打包并发布局部点云
            sensor_msgs::PointCloud2 lidar_msg;
            pcl::toROSMsg(*lidar_cloud, lidar_msg);
            lidar_msg.header.stamp = odom.header.stamp;
            lidar_msg.header.frame_id = "world";
            lidar_pub.publish(lidar_msg);
            last_lidar_pub = now;

            ROS_INFO("LiDAR point cloud contains %zu points", lidar_cloud->size());
        }

        idle.sleep();
    }

    return 0;
}