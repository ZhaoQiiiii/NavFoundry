#!/usr/bin/env python3
import os
import sys
import threading
from typing import Literal

import cv2
import message_filters
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import Bool


class PositionImageRecorder:
    def __init__(self, output_dir, image_dir, data_file):
        self.recording = False
        self.start_recording_time = None
        self.last_recording_time = None
        self.save_frequency = 5  # 数据记录频率 (Hz)
        self.save_period = 1.0 / self.save_frequency

        self.cam_names = {'camera0': '前', 'camera1': '后', 'camera2': '左', 'camera3': '右'}
        self.last_save_stamps = {'camera0': 0.0, 'camera1': 0.0, 'camera2': 0.0, 'camera3': 0.0}

        self.lock = threading.Lock()
        self.data_file = data_file
        self.file = None
        self.target_file = os.path.join(output_dir, "target_points.csv")
        self.bridge = CvBridge()

        self.target = None
        self.target_count = 0
        self.pos_close_tolerance = 0.1
        self.pos_range_tolerance = 1.0
        self.pos_variation_tolerance = 0.1
        self.last_pos = None
        self.last_pos_diff = None
        self.within_range_count = 0
        self.within_range_count_max = 10
        self.reached_target = False

        self.extra_frames_count = 0
        self.max_extra_frames = 5  # 达到目标点后所保存的图像帧数
        self.output_dir = output_dir
        self.odom_topic = '/drone_0_visual_slam/odom'

        # RGB Camera
        self.rgb_topic_suffix = '_gsplat/image/rgb/raw'
        self.rgb_encoding: Literal['Image', 'Compressed'] = 'Image'
        # self.rgb_topic_suffix = 'color/image/compressed'  # Unity
        # self.rgb_encoding: Literal['Image', 'Compressed'] = 'Compressed'
        self.image_dir = image_dir

        os.makedirs(self.image_dir, exist_ok=True)
        self.image_counters = {'camera0': 0, 'camera1': 0, 'camera2': 0, 'camera3': 0}
        self.camera_dirs = {
            'camera0': os.path.join(self.image_dir, 'front'),
            'camera1': os.path.join(self.image_dir, 'back'),
            'camera2': os.path.join(self.image_dir, 'left'),
            'camera3': os.path.join(self.image_dir, 'right')
        }
        for camera_dir in self.camera_dirs.values():
            os.makedirs(camera_dir, exist_ok=True)

        # Depth Camera
        self.record_depth = False  # Enable depth images recording!
        self.depth_topic_suffix = '_gsplat/image/depth/raw'
        self.depth_encoding: Literal['Image', 'Compressed'] = 'Image'
        self.depth_dir = os.path.join(os.path.dirname(image_dir), "depth_images")

        if self.record_depth:
            os.makedirs(self.depth_dir, exist_ok=True)
            self.depth_counters = {'camera0': 0, 'camera1': 0, 'camera2': 0, 'camera3': 0}
            self.depth_camera_dirs = {
                'camera0': os.path.join(self.depth_dir, 'front'),
                'camera1': os.path.join(self.depth_dir, 'back'),
                'camera2': os.path.join(self.depth_dir, 'left'),
                'camera3': os.path.join(self.depth_dir, 'right')
            }
            for depth_camera_dir in self.depth_camera_dirs.values():
                os.makedirs(depth_camera_dir, exist_ok=True)

        #
        # ROS Utils
        #

        # Msg Synchronizer
        self.syncers = {}
        odom_sub = message_filters.Subscriber(self.odom_topic, Odometry)

        for cam_id in self.cam_names.keys():
            rgb_encoding = Image if self.rgb_encoding == 'Image' else CompressedImage
            color_sub = message_filters.Subscriber(f'/{cam_id}{self.rgb_topic_suffix}', rgb_encoding)

            if self.record_depth:
                depth_encoding = Image if self.rgb_encoding == 'Image' else CompressedImage
                depth_sub = message_filters.Subscriber(f'/{cam_id}{self.depth_topic_suffix}', depth_encoding)
                subscribers = [color_sub, depth_sub, odom_sub]
            else:
                subscribers = [color_sub, odom_sub]

            ts = message_filters.ApproximateTimeSynchronizer(
                subscribers,
                queue_size=10,
                slop=0.1,
                allow_headerless=True
            )

            if self.record_depth:
                ts.registerCallback(lambda color_msg, depth_msg, odom_msg, cid=cam_id:
                                    self.sync_callback(color_msg, depth_msg, odom_msg, cid))
            else:
                ts.registerCallback(lambda color_msg, odom_msg, cid=cam_id:
                                    self.sync_callback(color_msg, None, odom_msg, cid))

            self.syncers[cam_id] = ts

        # Target Subsciber
        with open(self.target_file, 'w') as f:
            f.write("目标点ID,时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W\n")
        rospy.Subscriber("/uav_actions", PoseStamped, self.goal_callback)
        self.reached_pub = rospy.Publisher('/target_reached', Bool, queue_size=10)
        self.reached_status = False

        # 打印信息
        rospy.loginfo("位置和图像记录器已初始化！")
        print(f"记录编号: {os.path.basename(output_dir)}")
        print(f"目标点将存储在: {self.target_file}")

        print("摄像头图像将存储在:")
        for cam_id, cam_dir in self.camera_dirs.items():
            print(f"  {self.cam_names[cam_id]}摄像头: {os.path.basename(cam_dir)}/")

        if self.record_depth:
            print("深度图像将存储在:")
            for cam_id, depth_dir in self.depth_camera_dirs.items():
                print(f"  {self.cam_names[cam_id]}深度摄像头: {os.path.basename(depth_dir)}/")

    def goal_callback(self, target):
        with self.lock:
            # Case 1: Just use the preset initial goal
            if self.recording or self.reached_target: return

            # Case 2: EGO may modify target when collide with obs
            # if self.reached_target: return

            self.target = {
                'position': target.pose.position,
                'orientation': target.pose.orientation
            }

            # target_points.csv
            with open(self.target_file, 'a') as f:  # add
                self.target_count += 1
                pos = target.pose.position
                ori = target.pose.orientation
                f.write(f"{self.target_count},")
                f.write(f"{target.header.stamp.to_sec():.3f},")
                f.write(f"{pos.x:.3f},{pos.y:.3f},{pos.z:.3f},")
                f.write(f"{ori.x:.6f},{ori.y:.6f},{ori.z:.6f},{ori.w:.6f}\n")
            print(f"✓ 已保存目标点 #{self.target_count} 到 {os.path.basename(self.target_file)}")
            print(f"目标点位置: X={pos.x:.2f}, Y={pos.y:.2f}, Z={pos.z:.2f}")

            # data.csv
            if not self.recording:
                self.file = open(self.data_file, 'w')
                if not self.record_depth:
                    self.file.write("时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W,前摄像头图像\n")
                else:
                    self.file.write("时间戳(秒),位置X,位置Y,位置Z,姿态X,姿态Y,姿态Z,姿态W,前摄像头图像,前深度图像\n")

                self.recording = True  # 开始记录数据！
                self.start_recording_time = rospy.Time.now().to_sec()
                self.last_recording_time = self.start_recording_time
                print("✓ 开始记录位置数据和图像...")

    def sync_callback(self, color_msg, depth_msg, odom_msg, camera_id):
        with self.lock:
            if not self.recording: return

            # 控制数据记录频率
            current_stamp = max(
                color_msg.header.stamp.to_sec() if color_msg.header.stamp else 0,
                depth_msg.header.stamp.to_sec() if self.record_depth and depth_msg and depth_msg.header.stamp else 0,
                odom_msg.header.stamp.to_sec() if odom_msg.header.stamp else 0
            )
            if current_stamp - self.last_save_stamps[camera_id] < self.save_period: return
            self.last_save_stamps[camera_id] = current_stamp

            # 尝试保存数据
            try:
                cam_name = self.cam_names[camera_id]

                # RGB Image
                if self.rgb_encoding == 'Image':
                    cv_color = self.bridge.imgmsg_to_cv2(color_msg, "bgr8")
                else:
                    cv_color = self.bridge.compressed_imgmsg_to_cv2(color_msg, "rgb8")
                color_filename = f"{camera_id}_{self.image_counters[camera_id]:05d}.jpg"
                color_path = os.path.join(self.camera_dirs[camera_id], color_filename)
                cv2.imwrite(color_path, cv_color)
                self.image_counters[camera_id] += 1

                # Depth Image
                depth_filename = None
                if self.record_depth and depth_msg is not None:
                    if self.depth_encoding == 'Image':
                        cv_depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
                    else:
                        cv_depth = self.bridge.compressed_imgmsg_to_cv2(depth_msg, "passthrough")
                    cv_depth = np.nan_to_num(cv_depth, nan=0.0, posinf=0.0, neginf=0.0)
                    cv_depth = np.clip(cv_depth, 0.0, None)  # 只去掉负值
                    depth_mm = cv_depth * 1000.0
                    depth_16bit_raw = np.clip(depth_mm, 0, 65535).astype(np.uint16)
                    depth_filename = f"depth_{camera_id}_{self.depth_counters[camera_id]:05d}.png"
                    depth_path = os.path.join(self.depth_camera_dirs[camera_id], depth_filename)
                    cv2.imwrite(depth_path, depth_16bit_raw)
                    self.depth_counters[camera_id] += 1
                    print(f"✓ 已同步保存{cam_name}摄像头: {color_filename}, 深度: {depth_filename}")
                else:
                    print(f"✓ 已保存{cam_name}摄像头: {color_filename}")

                # Save data.csv
                if camera_id == 'camera0':
                    # 保存轨迹数据
                    current_time = odom_msg.header.stamp.to_sec() - self.start_recording_time
                    pos = odom_msg.pose.pose.position
                    ori = odom_msg.pose.pose.orientation
                    self.file.write(f"{current_time:.3f},{pos.x:.3f},{pos.y:.3f},{pos.z:.3f},")
                    self.file.write(f"{ori.x:.6f},{ori.y:.6f},{ori.z:.6f},{ori.w:.6f},")

                    if self.record_depth and depth_filename is not None:
                        self.file.write(f"{color_filename},{depth_filename}\n")
                    else:
                        self.file.write(f"{color_filename}\n")

                    # 检查是否抵达目标点
                    if self.target is not None and not self.reached_target:
                        if self.check_reached(pos, ori):
                            print("✓ 已到达目标点! 将额外记录2帧后停止...")
                            self.reached_target = True

                    # 检查是否需要额外记录
                    if self.reached_target:
                        self.extra_frames_count += 1
                        print(f"✓ 额外记录第 {self.extra_frames_count} 帧")

                        if self.extra_frames_count >= self.max_extra_frames:
                            print(f"✓ 已完成额外记录 {self.max_extra_frames} 帧! 将停止记录...")
                            self.stop_recording(f"已到达目标点并完成额外记录{self.max_extra_frames}帧")

            except Exception as e:
                rospy.logerr(f"处理摄像头 {camera_id} 数据时出错: {str(e)}")

    def check_reached(self, position, orientation):
        if self.target is None: return False

        # Pos Diff
        current_pos = np.array([position.x, position.y, position.z])
        target_posx = self.target['position'].x
        target_posy = self.target['position'].y
        target_posz = self.target['position'].z
        target_pos = np.array([target_posx, target_posy, target_posz])
        pos_diff = np.linalg.norm(current_pos - target_pos)

        # Pos within Range
        if (self.last_pos is not None
                and self.last_pos_diff is not None
                and pos_diff < self.pos_range_tolerance
                and self.last_pos_diff < self.pos_range_tolerance
                and np.linalg.norm(current_pos - self.last_pos) < self.pos_variation_tolerance):
            self.within_range_count = self.within_range_count + 1
        else:
            self.within_range_count = 0
        self.last_pos = current_pos
        self.last_pos_diff = pos_diff

        pos_reached = (pos_diff < self.pos_close_tolerance or
                       self.within_range_count > self.within_range_count_max)

        # Yaw Diff (unnecessary)
        def quaternion_to_yaw(q):
            siny_cosp = 2 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
            return np.arctan2(siny_cosp, cosy_cosp)

        def normalized_angle_diff(a, b):
            return ((a - b + np.pi) % (2 * np.pi)) - np.pi

        current_yaw = quaternion_to_yaw(orientation)
        target_yaw = quaternion_to_yaw(self.target['orientation'])
        yaw_diff = abs(normalized_angle_diff(current_yaw, target_yaw))
        yaw_reached = True

        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print(f"pos_diff:{pos_diff:.10f}")
        print(f"current_pos:{position.x:.10f}, {position.y:.10f}, {position.z:.10f}")
        print(f"target_pos:{target_posx:.10f}, {target_posy:.10f}, {target_posz:.10f}\n")

        print(f"yaw_diff:{yaw_diff:.10f}")
        print(f"current_yaw:{current_yaw:.10f}, target_yaw:{target_yaw:.10f}")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        return pos_reached & yaw_reached

    def stop_recording(self, reason):
        if not self.recording: return
        self.recording = False  # 结束数据记录！
        self.target = None
        self.target_count = 0
        self.extra_frames_count = 0

        if self.file:
            self.file.close()

        if self.reached_target:
            self.reached_target = False
            reached_msg = Bool()
            reached_msg.data = True
            self.reached_pub.publish(reached_msg)
            print("✓ 已发布目标点到达消息！")

        print(f"✓ 记录完成! 数据保存在 {self.output_dir}")
        print(f"位置数据: {os.path.basename(self.data_file)}")
        print(f"目标点数据: {os.path.basename(self.target_file)}")

        print("图像统计:")
        total_color = 0
        for cam_id, count in self.image_counters.items():
            print(f"  {self.cam_names[cam_id]}摄像头: {count} 张")
            total_color += count
        print(f"  彩色图像总计: {total_color} 张")

        total_depth = 0
        if self.record_depth:
            print("深度图像统计:")
            total_depth = 0
            for cam_id, count in self.depth_counters.items():
                print(f"  {self.cam_names[cam_id]}深度摄像头: {count} 张")
                total_depth += count
            print(f"  深度图像总计: {total_depth} 张")

        print(f"  所有图像总计: {total_color + total_depth} 张")
        rospy.signal_shutdown(reason)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        print("参数错误，请依次传入: 输出目录、图像目录、数据文件！")
        print("使用方法: python3 record_odom_image.py <output_dir> <image_dir> <data_file>")
        sys.exit(1)

    rospy.init_node('position_image_recorder')
    recorder = PositionImageRecorder(output_dir=sys.argv[1], image_dir=sys.argv[2], data_file=sys.argv[3])

    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        if recorder.file:
            recorder.file.close()
        print("脚本被中断! 已保存数据.")
