#!/usr/bin/env python3
import sys

import rospy
import tf.transformations
from geometry_msgs.msg import PoseStamped


class GoalSender:
    def __init__(self, x, y, z, roll, pitch, yaw):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.roll = float(roll)
        self.pitch = float(pitch)
        self.yaw = float(yaw)

        self.pub = rospy.Publisher('/uav_actions', PoseStamped, queue_size=1)
        rospy.sleep(1)

    def pub_goal(self):
        goal = PoseStamped()
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "world"

        goal.pose.position.x = self.x
        goal.pose.position.y = self.y
        goal.pose.position.z = self.z

        q = tf.transformations.quaternion_from_euler(self.roll, self.pitch, self.yaw)
        goal.pose.orientation.x = q[0]
        goal.pose.orientation.y = q[1]
        goal.pose.orientation.z = q[2]
        goal.pose.orientation.w = q[3]
        self.pub.publish(goal)

        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        rospy.loginfo("✓ 成功发送目标点到 /uav_actions: (%.3f, %.3f, %.3f) 姿态: (%.3f, %.3f, %.3f)",
                      self.x, self.y, self.z, self.roll, self.pitch, self.yaw)
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        rospy.sleep(0.5)


if __name__ == '__main__':
    if len(sys.argv) != 7:
        print("参数错误！")
        print("使用方法: python3 goal_sender.py <x> <y> <z> <roll> <pitch> <yaw>")
        sys.exit(1)

    rospy.init_node('goal_sender')
    sender = GoalSender(*sys.argv[1:7])
    sender.pub_goal()
