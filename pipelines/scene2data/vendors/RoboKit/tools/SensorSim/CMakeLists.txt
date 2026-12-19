cmake_minimum_required(VERSION 3.24)
project(lidar_render C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(SENSOR_SIM_BUILD_OPENGL_REFERENCE
  "Build the legacy OpenGL reference renderers and their tests" OFF)
option(SENSOR_SIM_ENABLE_CUDA
  "Build the CUDA backend when a CUDA compiler is available" OFF)

set(LIDAR_RENDER_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/marsim_render/" CACHE STRING "marsim_render ROOT_DIR")
set(SENSOR_SIM_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/configs/shaders" CACHE STRING "SensorSim shader directory")
add_definitions(-DROOT_DIR="${LIDAR_RENDER_ROOT_DIR}")
add_definitions(-DSENSOR_SIM_SHADER_DIR="${SENSOR_SIM_SHADER_DIR}")

find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(jsoncpp REQUIRED)
find_package(Threads REQUIRED)

if (SENSOR_SIM_BUILD_OPENGL_REFERENCE)
  find_package(PCL REQUIRED COMPONENTS common io features filters kdtree search)
  find_package(OpenCV REQUIRED)
  find_package(glfw3 REQUIRED)
  find_package(OpenGL REQUIRED)
  find_package(OpenMP REQUIRED)
else()
  find_package(PCL REQUIRED COMPONENTS common io)
endif()

set(SENSOR_SIM_CUDA_AVAILABLE OFF)
if (SENSOR_SIM_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if (CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90"
        CACHE STRING "CUDA architectures" FORCE)
    endif()
    find_package(CUDAToolkit REQUIRED)
    set(SENSOR_SIM_CUDA_AVAILABLE ON)
    message(STATUS "SensorSim CUDA backend enabled: ${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(STATUS "SensorSim: SENSOR_SIM_ENABLE_CUDA=ON but no CUDA compiler; building CPU-only")
  endif()
endif()

include_directories(${PCL_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS})

if (SENSOR_SIM_BUILD_OPENGL_REFERENCE)
  include_directories(${OpenCV_INCLUDE_DIRS})

  add_library(glad STATIC marsim_render/include/glad/glad.c)
  target_include_directories(glad PUBLIC marsim_render/include)
  target_link_libraries(glad PUBLIC ${CMAKE_DL_LIBS})

  add_library(marsim_render STATIC marsim_render/src/marsim_render.cpp)
  target_include_directories(marsim_render PUBLIC marsim_render/include)
  target_include_directories(marsim_render PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(marsim_render PUBLIC
    ${PCL_LIBRARIES} ${OpenCV_LIBRARIES} glfw OpenGL::GL
    yaml-cpp OpenMP::OpenMP_CXX glad Eigen3::Eigen)

  add_library(depth_renderer STATIC src/depth_renderer.cpp)
  target_link_libraries(depth_renderer PUBLIC
    sensor_config ${PCL_LIBRARIES} glfw OpenGL::GL glad Eigen3::Eigen)
endif()

add_library(protocol STATIC src/protocol.cpp)
target_include_directories(protocol PUBLIC src)
target_link_libraries(protocol PUBLIC Eigen3::Eigen jsoncpp_lib)

add_library(sensor_config STATIC src/sensor_config.cpp)
target_include_directories(sensor_config PUBLIC src)
target_link_libraries(sensor_config PUBLIC Eigen3::Eigen yaml-cpp)

add_library(render_scene STATIC src/render_scene.cpp)
target_include_directories(render_scene PUBLIC src)
target_link_libraries(render_scene PUBLIC sensor_config ${PCL_LIBRARIES} Eigen3::Eigen)

add_library(lidar_pattern STATIC src/lidar_pattern.cpp)
target_include_directories(lidar_pattern PUBLIC src)
target_link_libraries(lidar_pattern PUBLIC sensor_config)

add_library(cpu_backend STATIC
  src/cpu_backend.cpp src/cpu_depth_renderer.cpp src/cpu_lidar_renderer.cpp)
target_include_directories(cpu_backend PUBLIC src)
target_link_libraries(cpu_backend PUBLIC
  lidar_pattern sensor_config Eigen3::Eigen)

add_library(sensor_geometry STATIC src/sensor_geometry.cpp)
target_link_libraries(sensor_geometry PUBLIC sensor_config Eigen3::Eigen)

if (SENSOR_SIM_CUDA_AVAILABLE)
  add_library(cuda_backend STATIC
    src/cuda_backend.cpp src/cuda_depth_renderer.cpp src/cuda_lidar_renderer.cpp
    src/cuda_backend.cu src/cuda_depth_renderer.cu src/cuda_lidar_renderer.cu)
  target_include_directories(cuda_backend PUBLIC src)
  target_link_libraries(cuda_backend PUBLIC
    cpu_backend sensor_config Eigen3::Eigen CUDA::cudart)
else()
  add_library(cuda_backend STATIC src/cuda_backend_stub.cpp)
  target_include_directories(cuda_backend PUBLIC src)
  target_link_libraries(cuda_backend PUBLIC
    cpu_backend sensor_config Eigen3::Eigen)
endif()

add_library(render_engine STATIC src/render_engine.cpp)
target_include_directories(render_engine PUBLIC src)
target_link_libraries(render_engine PUBLIC cpu_backend cuda_backend)

add_library(sensor_sim_server STATIC src/sensor_sim_server.cpp)
target_include_directories(sensor_sim_server PUBLIC src)
target_link_libraries(sensor_sim_server PUBLIC
  render_engine render_scene lidar_pattern sensor_config sensor_geometry
  sensor_protocol sensor_scheduler Threads::Threads)

add_library(lidar_render_server STATIC src/lidar_render_server.cpp)
target_include_directories(lidar_render_server PUBLIC src)
target_link_libraries(lidar_render_server PUBLIC
  render_engine render_scene lidar_pattern sensor_config sensor_geometry
  protocol yaml-cpp Threads::Threads)

add_library(sensor_protocol STATIC src/sensor_protocol.cpp)
target_link_libraries(sensor_protocol PUBLIC protocol Eigen3::Eigen jsoncpp_lib)

add_library(sensor_scheduler STATIC src/sensor_scheduler.cpp)
target_include_directories(sensor_scheduler PUBLIC src)

enable_testing()

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
add_executable(protocol_test tests/protocol_test.cpp)
target_link_libraries(protocol_test PRIVATE protocol)
add_test(NAME protocol_test COMMAND protocol_test)

add_executable(sensor_config_test tests/sensor_config_test.cpp)
target_link_libraries(sensor_config_test PRIVATE sensor_config)
target_compile_definitions(sensor_config_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME sensor_config_test COMMAND sensor_config_test)

add_executable(scene_cloud_test tests/scene_cloud_test.cpp)
target_include_directories(scene_cloud_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(scene_cloud_test PRIVATE render_scene ${PCL_LIBRARIES})
target_compile_definitions(scene_cloud_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME scene_cloud_test COMMAND scene_cloud_test)

add_executable(sensor_geometry_test tests/sensor_geometry_test.cpp)
target_link_libraries(sensor_geometry_test PRIVATE sensor_geometry sensor_config)
add_test(NAME sensor_geometry_test COMMAND sensor_geometry_test)

add_executable(cpu_depth_renderer_test tests/cpu_depth_renderer_test.cpp)
target_link_libraries(cpu_depth_renderer_test PRIVATE cpu_backend render_scene)
target_compile_definitions(cpu_depth_renderer_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME cpu_depth_renderer_test COMMAND cpu_depth_renderer_test)

add_executable(lidar_pattern_test tests/lidar_pattern_test.cpp)
target_link_libraries(lidar_pattern_test PRIVATE
  lidar_pattern sensor_config jsoncpp_lib)
target_compile_definitions(lidar_pattern_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME lidar_pattern_test COMMAND lidar_pattern_test)

add_executable(cpu_lidar_renderer_test tests/cpu_lidar_renderer_test.cpp)
target_link_libraries(cpu_lidar_renderer_test PRIVATE cpu_backend)
target_compile_definitions(cpu_lidar_renderer_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME cpu_lidar_renderer_test COMMAND cpu_lidar_renderer_test)

add_executable(cuda_depth_renderer_test tests/cuda_depth_renderer_test.cpp)
target_link_libraries(cuda_depth_renderer_test PRIVATE cuda_backend cpu_backend)
add_test(NAME cuda_depth_renderer_test COMMAND cuda_depth_renderer_test)
set_tests_properties(cuda_depth_renderer_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(cuda_lidar_renderer_test tests/cuda_lidar_renderer_test.cpp)
target_link_libraries(cuda_lidar_renderer_test PRIVATE
  cuda_backend cpu_backend lidar_pattern)
target_compile_definitions(cuda_lidar_renderer_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME cuda_lidar_renderer_test COMMAND cuda_lidar_renderer_test)
set_tests_properties(cuda_lidar_renderer_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(render_engine_test tests/render_engine_test.cpp)
target_link_libraries(render_engine_test PRIVATE render_engine cpu_backend cuda_backend)
add_test(NAME render_engine_test COMMAND render_engine_test)
endif()

# Production TCP services: CPU-only and CUDA builds both produce complete
# binaries; the legacy OpenGL renderers are no longer linked.
add_executable(sensor_sim_tcp src/sensor_sim_tcp.cpp)
target_link_libraries(sensor_sim_tcp PRIVATE sensor_sim_server)

add_executable(lidar_render_tcp src/lidar_render_tcp.cpp)
target_link_libraries(lidar_render_tcp PRIVATE lidar_render_server yaml-cpp)

# Host-side capability probe installed into the runtime image.
add_executable(sensor_cuda_probe src/cuda_probe.cpp)
target_link_libraries(sensor_cuda_probe PRIVATE cuda_backend)

if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
# Test-only server with an injected failing CUDA factory.
add_executable(server_backend_fault_test tests/server_backend_fault_test.cpp)
target_link_libraries(server_backend_fault_test PRIVATE
  sensor_sim_server render_engine render_scene)

add_executable(benchmark_backends tests/benchmark_backends.cpp)
target_link_libraries(benchmark_backends PRIVATE
  cpu_backend cuda_backend render_scene)
if (SENSOR_SIM_CUDA_AVAILABLE)
  target_link_libraries(benchmark_backends PRIVATE CUDA::cudart)
  target_compile_definitions(benchmark_backends PRIVATE SENSOR_SIM_BENCH_CUDA=1)
endif()
if (SENSOR_SIM_BUILD_OPENGL_REFERENCE)
  target_link_libraries(benchmark_backends PRIVATE
    depth_renderer marsim_render)
  target_compile_definitions(benchmark_backends PRIVATE SENSOR_SIM_BENCH_GL=1)
endif()

add_executable(sensor_protocol_test tests/sensor_protocol_test.cpp)
target_link_libraries(sensor_protocol_test PRIVATE sensor_protocol protocol)
target_compile_definitions(sensor_protocol_test PRIVATE
  SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME sensor_protocol_test COMMAND sensor_protocol_test)

add_executable(sensor_scheduler_test tests/sensor_scheduler_test.cpp)
target_link_libraries(sensor_scheduler_test PRIVATE sensor_scheduler)
add_test(NAME sensor_scheduler_test COMMAND sensor_scheduler_test)
endif()

if (SENSOR_SIM_BUILD_OPENGL_REFERENCE AND
    EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  add_executable(render_once tests/render_once.cpp)
  target_link_libraries(render_once PRIVATE marsim_render)

  # Requires an OpenGL context; run explicitly under DISPLAY or Xvfb instead
  # of ctest.
  add_executable(depth_renderer_test tests/depth_renderer_test.cpp)
  target_link_libraries(depth_renderer_test PRIVATE
    depth_renderer sensor_geometry marsim_render)
  target_compile_definitions(depth_renderer_test PRIVATE
    SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

  # Test-only JSON baseline of the legacy OpenGL renderers.
  add_executable(render_reference tests/render_reference.cpp)
  target_link_libraries(render_reference PRIVATE
    depth_renderer marsim_render sensor_config jsoncpp_lib)

  # CPU vs legacy GL; requires an OpenGL context, run explicitly under Xvfb.
  add_executable(depth_backend_compare_test tests/depth_backend_compare_test.cpp)
  target_link_libraries(depth_backend_compare_test PRIVATE
    cpu_backend depth_renderer render_scene)
  target_compile_definitions(depth_backend_compare_test PRIVATE
    SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

  add_executable(lidar_backend_compare_test tests/lidar_backend_compare_test.cpp)
  target_link_libraries(lidar_backend_compare_test PRIVATE
    cpu_backend marsim_render render_scene lidar_pattern)
  target_compile_definitions(lidar_backend_compare_test PRIVATE
    SENSOR_SIM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
endif()
