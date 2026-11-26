#!/bin/bash

cd "$(dirname "${BASH_SOURCE[0]}")/../../runtime/ros_utils" || exit 1
source devel/setup.bash
roslaunch ros_tcp_endpoint endpoint.launch  
