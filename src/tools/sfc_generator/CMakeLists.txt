cmake_minimum_required(VERSION 3.10)
project(sfc_generator)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall -g")

# 二进制输出到 src/tools/sfc_generator/bin/
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

# Eigen3：容器内默认在 /usr/include/eigen3
find_package(Eigen3 REQUIRED PATHS /usr/include/eigen3 /usr/local/include/eigen3)

# gcopter 几何工具头文件路径（从项目根推导）
get_filename_component(PROJECT_ROOT "${CMAKE_SOURCE_DIR}/../.." ABSOLUTE)
set(GCOPTER_GEO_DIR "${PROJECT_ROOT}/ros_ws/ego-planner-sfc/src/planner/ego_planner/traj_opt/include/optimizer/gcopter_geo")

include_directories(
    ${GCOPTER_GEO_DIR}
    ${EIGEN3_INCLUDE_DIRS}
)

add_executable(sfc_generate sfc_generate.cpp)
