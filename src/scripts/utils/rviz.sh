#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../../ros_ws/ego-planner-v3"
source devel/setup.bash
roslaunch ego_planner rviz.launch
