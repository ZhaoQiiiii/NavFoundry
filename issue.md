# init_yaw 180° 初始化异常

## 现象

`init_yaw = π (180°)` 时，无人机启动后掉高度/摆动，然后恢复。

## 已验证正确的部分

- ROS 参数链路：`task.txt → collect_group.sh → gcopter.sh → launch → C++ param` ✅
- 模拟器初始状态：`state.R = AngleAxisd(π)` → R 矩阵 `[-1,0,0;0,-1,0;0,0,1]` ✅
- odom 数据：`q=(0,0,1,0)`, `yaw=-π` ✅
- default command quaternion 修复：与 `init_yaw` 对齐 ✅
- `getControl` R 矩阵修复：`use_external_yaw=false` 时直读 `state.R`，不再分解重建 ✅
- 45° 初始化：完全正常 ✅

## 剩余问题

`des_yaw = +π` 与 `current_yaw = -π` 符号不匹配：

```
simulator odom yaw:     -3.1412 rad  (-π, 来自 tf::getYaw / atan2)
controller des_yaw:     +3.1420 rad  (+π, 来自 so3_control/init_state_yaw)
```

±π 在旋转矩阵和四元数层面等价，但在控制器 `calculateControl` 中：
```cpp
b1d = (cos(des_yaw), sin(des_yaw), 0);  // sin(+π)=+ε, sin(-π)=-ε
```
`b1d` 的 y 分量符号微小差异可能导致 `b2c = b3c.cross(b1d)` 方向反转 → R 矩阵瞬时跳变 → 推力震荡。

## 排查方向

1. 在 `so3_control_nodelet` 初始化时，将 `init_yaw_` 归一化到与 `current_yaw_` 相同的 [-π, π] 范围
2. 在 `calculateControl` 中保证 `b1d` 对 ±π 的数值稳定性
3. 在模拟器初始化时直接将 yaw 存入 [0, 2π) 范围

## 影响范围

仅影响 `init_yaw = ±π`（180°）边界情况。其他角度（45°, 90° 等）不受影响。

## 相关文件

- `src/ros_ws/planner/src/utils/so3_quadrotor_simulator/src/quadrotor_simulator_so3.cpp`
- `src/ros_ws/planner/src/utils/so3_control/src/so3_control_nodelet.cpp`
- `src/ros_ws/planner/src/utils/so3_control/src/SO3Control.cpp`
- `src/ros_ws/planner/src/utils/uav_utils/include/uav_utils/geometry_utils.h` (R_to_ypr)

## 临时方案

object mode 测试用 `init_yaw = 0`（默认），orbit mode 的实际 yaw 不会恰好等于 π。



Note: 记得删除 gcopter 中的调试信息代码！