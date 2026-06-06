#include "gspc_publisher/gspc_publisher_node.h"

#include <cmath>

#include <pcl/common/centroid.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/ply_io.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl_conversions/pcl_conversions.h>

#include <sensor_msgs/PointCloud2.h>

namespace gspc_publisher {

//
// SensorManager
//

void SensorManager::init(ros::NodeHandle &nh) {
    nh.param<std::string>("odom_topic", odom_topic_, "/odom");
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

//
// PLY 加载 + 可选体素降采样
//

bool loadAndDownsamplePLY(const std::string &ply_path, bool enable_downsample, float leaf_size,
                          PointCloudPtr &out_cloud) {
    PointCloudPtr raw(new pcl::PointCloud<PointT>);
    if (pcl::io::loadPLYFile<PointT>(ply_path, *raw) == -1) {
        ROS_ERROR_STREAM("loadAndDownsamplePLY: cannot read PLY: " << ply_path);
        return false;
    }
    ROS_INFO_STREAM("loadAndDownsamplePLY: raw points = " << raw->size());

    out_cloud.reset(new pcl::PointCloud<PointT>);
    if (enable_downsample) {
        pcl::VoxelGrid<PointT> vg;
        vg.setInputCloud(raw);
        vg.setLeafSize(leaf_size, leaf_size, leaf_size);
        vg.filter(*out_cloud);
        ROS_INFO_STREAM("loadAndDownsamplePLY: downsampled points = " << out_cloud->size());
    } else {
        *out_cloud = *raw;
        ROS_INFO_STREAM("loadAndDownsamplePLY: downsample disabled, points = " << out_cloud->size());
    }
    return !out_cloud->empty();
}

//
// 地面对齐：RANSAC 近水平平面 -> 旋转法向到 +Z -> 平移到 z=0
//

bool alignGroundToZ0(const PointCloudConstPtr &in_cloud, const GroundAlignParams &p, PointCloudConstPtr &out_cloud,
                     Eigen::Affine3f &T_out) {
    T_out = Eigen::Affine3f::Identity();

    if (!p.enable) {
        out_cloud = in_cloud;
        ROS_INFO("alignGroundToZ0: disabled, passthrough.");
        return false;
    }
    if (!in_cloud || in_cloud->empty()) {
        ROS_WARN("alignGroundToZ0: empty input cloud.");
        out_cloud = in_cloud;
        return false;
    }

    // RANSAC 近水平平面
    pcl::SACSegmentation<PointT> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(p.max_iter);
    seg.setDistanceThreshold(p.ransac_dist);
    seg.setAxis(Eigen::Vector3f::UnitZ());
    seg.setEpsAngle(p.eps_deg * static_cast<float>(M_PI / 180.0));

    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::ModelCoefficients::Ptr coeff(new pcl::ModelCoefficients);
    seg.setInputCloud(in_cloud);
    seg.segment(*inliers, *coeff);

    if (!coeff || coeff->values.size() < 4 || inliers->indices.empty()) {
        ROS_WARN("alignGroundToZ0: RANSAC failed, passthrough.");
        out_cloud = in_cloud;
        return false;
    }

    Eigen::Vector3f n(coeff->values[0], coeff->values[1], coeff->values[2]);
    if (n.norm() < 1e-6f) {
        ROS_WARN("alignGroundToZ0: invalid normal, passthrough.");
        out_cloud = in_cloud;
        return false;
    }
    n.normalize();
    if (n.dot(Eigen::Vector3f::UnitZ()) < 0.f)
        n = -n;

    // 地面质心
    PointCloudPtr ground(new pcl::PointCloud<PointT>);
    pcl::ExtractIndices<PointT> ex;
    ex.setInputCloud(in_cloud);
    ex.setIndices(inliers);
    ex.filter(*ground);
    Eigen::Vector4f c4;
    pcl::compute3DCentroid(*ground, c4);
    Eigen::Vector3f p0 = c4.head<3>();

    // n -> +Z
    Eigen::Quaternionf q = Eigen::Quaternionf::FromTwoVectors(n, Eigen::Vector3f::UnitZ());
    Eigen::Matrix3f R = q.toRotationMatrix();
    Eigen::Vector3f p0_rot = R * p0;
    Eigen::Translation3f trans(0.f, 0.f, -p0_rot.z());
    T_out = trans * Eigen::Affine3f(R);

    PointCloudPtr aligned(new pcl::PointCloud<PointT>);
    pcl::transformPointCloud(*in_cloud, *aligned, T_out.matrix());
    out_cloud = aligned;
    ROS_INFO("alignGroundToZ0: aligned dz=%.4f m, inliers=%zu / %zu", -p0_rot.z(), ground->size(), in_cloud->size());
    return true;
}

//
// 空间分块构建
//

void buildBlockMap(const PointCloudConstPtr &cloud, float block_size, BlockMap &out_map) {
    out_map.clear();
    out_map.reserve(1024);

    auto idx_of = [&](float v) -> int { return static_cast<int>(std::floor(v / block_size)); };
    const float half_diag = (std::sqrt(3.0f) * block_size) / 2.0f;

    for (std::size_t i = 0; i < cloud->points.size(); ++i) {
        const auto &p = cloud->points[i];
        BlockKey k{idx_of(p.x), idx_of(p.y), idx_of(p.z)};
        auto it = out_map.find(k);
        if (it == out_map.end()) {
            Block blk;
            blk.half_diag = half_diag;
            blk.indices.push_back(static_cast<int>(i));
            out_map.emplace(k, std::move(blk));
        } else {
            it->second.indices.push_back(static_cast<int>(i));
        }
    }

    for (auto &kv : out_map) {
        Block &b = kv.second;
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        for (int idx : b.indices) {
            const auto &pt = cloud->points[idx];
            sum += Eigen::Vector3f(pt.x, pt.y, pt.z);
        }
        b.center = sum / static_cast<float>(b.indices.size());
    }
}

} // namespace gspc_publisher

//
// 节点主程序
//

using namespace gspc_publisher;

int main(int argc, char **argv) {
    ros::init(argc, argv, "gspc_publisher_node");
    ros::NodeHandle nh("~");

    //
    // 参数
    //

    std::string ply_file, point_topic, lidar_topic;
    bool enable_down, lidar_enable, lidar_downsample_enable, lidar_spherical;
    double point_rate_hz, leaf_size, block_size;
    double lidar_rate_hz, lidar_max_range, lidar_min_range;
    double lidar_hfov_deg, lidar_vfov_up_deg, lidar_vfov_dn_deg, lidar_voxel_size;

    nh.param<std::string>("ply_file", ply_file, "3dgs.ply");

    nh.param<std::string>("topic_name", point_topic, "/ply_points");
    nh.param<double>("point_rate_hz", point_rate_hz, 1.0);
    nh.param<bool>("enable_downsample", enable_down, true);
    nh.param<double>("leaf_size", leaf_size, 0.05);
    nh.param<double>("block_size", block_size, 0.5);

    nh.param<bool>("lidar_enable", lidar_enable, true);
    nh.param<std::string>("lidar_topic", lidar_topic, "/mid360/points");
    nh.param<double>("lidar_rate_hz", lidar_rate_hz, 10.0);
    nh.param<double>("lidar_max_range", lidar_max_range, 5.0);
    nh.param<double>("lidar_min_range", lidar_min_range, 0.05);
    // 球形感知开关：true 表示忽略 HFOV/VFOV，仅按距离截取（推荐）
    nh.param<bool>("lidar_spherical", lidar_spherical, true);
    nh.param<double>("lidar_hfov_deg", lidar_hfov_deg, 360.0);
    nh.param<double>("lidar_vfov_up_deg", lidar_vfov_up_deg, 15.0);
    nh.param<double>("lidar_vfov_dn_deg", lidar_vfov_dn_deg, -25.0);
    nh.param<bool>("lidar_downsample_enable", lidar_downsample_enable, true);
    nh.param<double>("lidar_voxel_size", lidar_voxel_size, 0.10);

    // FOV 模式阈值（仅 lidar_spherical=false 时使用）
    const float hfov_rad = static_cast<float>(lidar_hfov_deg * M_PI / 180.0);
    const float vup_rad = static_cast<float>(lidar_vfov_up_deg * M_PI / 180.0);
    const float vdn_rad = static_cast<float>(lidar_vfov_dn_deg * M_PI / 180.0);

    //
    // 初始化：odom、PLY、地面对齐、Block 索引
    //

    SensorManager sensor_mgr;
    sensor_mgr.init(nh);
    ros::Subscriber odom_sub =
        nh.subscribe<nav_msgs::Odometry>(sensor_mgr.getOdomTopic(), 50, &SensorManager::odomCallback, &sensor_mgr);

    PointCloudPtr cloud;
    if (!loadAndDownsamplePLY(ply_file, enable_down, static_cast<float>(leaf_size), cloud)) {
        ROS_ERROR("Failed to load/process PLY.");
        return 1;
    }

    GroundAlignParams ga;
    nh.param<bool>("enable_ground_align", ga.enable, ga.enable);
    {
        double tmp = ga.ransac_dist;
        nh.param<double>("ground_ransac_dist", tmp, tmp);
        ga.ransac_dist = static_cast<float>(tmp);
        tmp = ga.eps_deg;
        nh.param<double>("ground_eps_deg", tmp, tmp);
        ga.eps_deg = static_cast<float>(tmp);
        nh.param<int>("ground_max_iter", ga.max_iter, ga.max_iter);
    }

    PointCloudConstPtr full_cloud;
    Eigen::Affine3f T_align;
    alignGroundToZ0(cloud, ga, full_cloud, T_align);

    ROS_INFO("Building spatial blocks (block_size = %.3f m)...", block_size);
    BlockMap block_map;
    const float bs = static_cast<float>(block_size);
    buildBlockMap(full_cloud, bs, block_map);
    ROS_INFO("Built %zu spatial blocks (points=%zu).", block_map.size(), full_cloud->points.size());

    //
    // ROS 发布器
    //

    ros::Publisher pc_pub = nh.advertise<sensor_msgs::PointCloud2>(point_topic, 1, true);
    ros::Publisher lidar_pub = nh.advertise<sensor_msgs::PointCloud2>(lidar_topic, 1);

    sensor_msgs::PointCloud2 pc2_msg;
    pcl::toROSMsg(*full_cloud, pc2_msg);
    pc2_msg.header.frame_id = "world";

    const ros::Duration point_period(1.0 / std::max(1e-6, point_rate_hz));
    const ros::Duration lidar_period(1.0 / std::max(1e-3, lidar_rate_hz));
    ros::Time last_point_pub(0), last_lidar_pub(0), last_odom_stamp(0);

    ros::Rate idle(500.0);

    //
    // 主循环
    //

    while (ros::ok()) {
        ros::spinOnce();
        const ros::Time now = ros::Time::now();

        // 1. 全局点云（latched，低频）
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

        const nav_msgs::Odometry odom = sensor_mgr.getOdomCopy();

        // 2. 局部 LiDAR 点云
        if (lidar_enable && ((now - last_lidar_pub) >= lidar_period) && (odom.header.stamp != last_odom_stamp)) {
            last_odom_stamp = odom.header.stamp;

            const Eigen::Vector3f t_wb(odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z);

            PointCloudPtr lidar_cloud(new pcl::PointCloud<PointT>);
            lidar_cloud->reserve(200000);

            const float R_max = static_cast<float>(lidar_max_range);
            const float R_min = static_cast<float>(lidar_min_range);
            const float R_max_sq = R_max * R_max;
            const float R_min_sq = R_min * R_min;

            if (lidar_spherical) {
                // 球形感知：仅按距离截取，跳过 FOV / 旋转，按 AABB 索引范围 probe block
                const int ix_min = static_cast<int>(std::floor((t_wb.x() - R_max) / bs));
                const int ix_max = static_cast<int>(std::floor((t_wb.x() + R_max) / bs));
                const int iy_min = static_cast<int>(std::floor((t_wb.y() - R_max) / bs));
                const int iy_max = static_cast<int>(std::floor((t_wb.y() + R_max) / bs));
                const int iz_min = static_cast<int>(std::floor((t_wb.z() - R_max) / bs));
                const int iz_max = static_cast<int>(std::floor((t_wb.z() + R_max) / bs));

                for (int ix = ix_min; ix <= ix_max; ++ix) {
                    for (int iy = iy_min; iy <= iy_max; ++iy) {
                        for (int iz = iz_min; iz <= iz_max; ++iz) {
                            auto it = block_map.find(BlockKey{ix, iy, iz});
                            if (it == block_map.end())
                                continue;
                            const Block &blk = it->second;

                            const float d_center = (blk.center - t_wb).norm();
                            if (d_center - blk.half_diag > R_max)
                                continue;
                            if (d_center + blk.half_diag < R_min)
                                continue;

                            // 整块都落在 [R_min, R_max] 球壳内 -> 跳过逐点距离判定
                            const bool fully_in =
                                (d_center + blk.half_diag <= R_max) && (d_center - blk.half_diag >= R_min);
                            if (fully_in) {
                                for (int idx : blk.indices) {
                                    const auto &pw = full_cloud->points[idx];
                                    lidar_cloud->push_back(PointT{pw.x, pw.y, pw.z});
                                }
                            } else {
                                for (int idx : blk.indices) {
                                    const auto &pw = full_cloud->points[idx];
                                    const float dx = pw.x - t_wb.x();
                                    const float dy = pw.y - t_wb.y();
                                    const float dz = pw.z - t_wb.z();
                                    const float r_sq = dx * dx + dy * dy + dz * dz;
                                    if (r_sq < R_min_sq || r_sq > R_max_sq)
                                        continue;
                                    lidar_cloud->push_back(PointT{pw.x, pw.y, pw.z});
                                }
                            }
                        }
                    }
                }
            } else {
                // FOV 模式（保留作为兼容路径）
                const Eigen::Quaternionf q_wb(odom.pose.pose.orientation.w, odom.pose.pose.orientation.x,
                                              odom.pose.pose.orientation.y, odom.pose.pose.orientation.z);
                const Eigen::Matrix3f R_bw = q_wb.toRotationMatrix().transpose();

                for (const auto &kv : block_map) {
                    const Block &blk = kv.second;
                    Eigen::Vector3f p_b_center = R_bw * (blk.center - t_wb);
                    const float r_center = p_b_center.norm();
                    if (r_center - blk.half_diag > R_max)
                        continue;
                    if (r_center + blk.half_diag < R_min)
                        continue;

                    for (int idx : blk.indices) {
                        const auto &pw = full_cloud->points[idx];
                        Eigen::Vector3f pb = R_bw * (Eigen::Vector3f(pw.x, pw.y, pw.z) - t_wb);
                        const float x = pb.x(), y = pb.y(), z = pb.z();
                        const float r = std::sqrt(x * x + y * y + z * z);
                        if (r < R_min || r > R_max)
                            continue;

                        const float az = std::atan2(y, x);
                        const float el = std::atan2(z, std::sqrt(x * x + y * y));
                        if (hfov_rad < static_cast<float>(2.0 * M_PI)) {
                            if (std::fabs(az) > 0.5f * hfov_rad)
                                continue;
                        }
                        if (el > vup_rad || el < vdn_rad)
                            continue;

                        lidar_cloud->push_back(PointT{pw.x, pw.y, pw.z});
                    }
                }
            }

            // 局部点云体素降采样
            if (lidar_downsample_enable && !lidar_cloud->empty()) {
                pcl::VoxelGrid<PointT> vg;
                vg.setInputCloud(lidar_cloud);
                vg.setLeafSize(static_cast<float>(lidar_voxel_size), static_cast<float>(lidar_voxel_size),
                               static_cast<float>(lidar_voxel_size));
                PointCloudPtr filtered(new pcl::PointCloud<PointT>);
                vg.filter(*filtered);
                lidar_cloud.swap(filtered);
            }

            sensor_msgs::PointCloud2 lidar_msg;
            pcl::toROSMsg(*lidar_cloud, lidar_msg);
            lidar_msg.header.stamp = odom.header.stamp;
            lidar_msg.header.frame_id = "world";
            lidar_pub.publish(lidar_msg);
            last_lidar_pub = now;

            ROS_INFO_THROTTLE(2.0, "LiDAR point cloud contains %zu points", lidar_cloud->size());
        }

        idle.sleep();
    }

    return 0;
}
