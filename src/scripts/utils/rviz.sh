#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../../ros_ws/gcopter"
source devel/setup.bash
roslaunch gcopter rviz.launch
