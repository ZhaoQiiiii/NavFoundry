#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")/../../ros_ws/ego-planner-sfc"
source devel/setup.bash
roslaunch ego_planner rviz.launch
