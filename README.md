# real_robot_pallet

面向 **灵猴 Linkhou 真机 + 本机 NX（192.168.254.101）** 的码垛相关 ROS 2 工作空间。

- **底盘**：Cyclone DDS 域 `0` ↔ `192.168.254.100`
- **双臂 / 躯干**：EAI-PX Backend HTTP（默认 `http://127.0.0.1:8800`，内部域 76）

## 包一览

| 包 / 路径 | 作用 |
|-----------|------|
| `src/driver` | Linkhou `SetMotorCmd` / `MotorsData` 消息 |
| `src/wheel_robot_apriltag` | 地砖 AprilTag 定位 + 底盘导航（`tile_nav_real`） |
| `src/wheel_robot_nav` | 舵轮桥、传感器 RViz |
| `src/wheel_robot_hw` | **EAI-PX 双臂/躯干 HTTP 桥**（吸盘暂模拟） |
| `src/wheel_robot_stack` | 垛型 / `stack_boxes`（仍含 MoveIt 仿真路径；真机先走桥接接口） |
| `config/cyclonedds.xml` | **NX 网口 `enP1p1s0` 配置** |
| `tools/` | 环境、编译、可视化、定位、EAI 桥 |

## 依赖

- Ubuntu 22.04 + ROS 2 Humble  
- `ros-humble-rmw-cyclonedds-cpp`、`cv_bridge`、OpenCV、NumPy、AprilTag  
- 本机已配好 `/home/nvidia/cyclonedds.xml` 或使用仓库内 `config/cyclonedds.xml`  
- 双臂：EAI-PX `deploy/nx/start.sh` 已启动 Backend

## 编译

```bash
cd /home/nvidia/CYM/real_robot_pallet
tools/build.sh
```

## 日常（每个终端先 source）

```bash
source tools/ros_env_real.sh
```

| 步骤 | 命令 |
|------|------|
| 传感器 RViz | `tools/sensor_view_real.sh` |
| 地砖定位 | `tools/tile_nav_real.sh` |
| 导航 | `tools/tile_nav_real.sh navigate:=true goals:="C2@0"` |
| 可选头部 D435 | `tools/tile_nav_real.sh d435_image:=/camera/camera/color/image_raw d435_info:=/camera/camera/color/camera_info` |
| EAI 双臂桥 | `tools/eai_bridge.sh` |
| 使能手臂 | `ros2 service call /eai_px_bridge/enable_arms std_srvs/srv/Trigger {}` |
| 下发关节 | `ros2 topic pub --once /eai/arm_command sensor_msgs/msg/JointState "{name: ['Link1_L_joint'], position: [0.0]}"` |

定位默认只订底盘前相机 `/driver/camera/camera_front/image/Data`（Best Effort）；无 `camera_info` 时用地图内参并按首帧分辨率缩放。

## 真机分层进度

1. **可用**：Cyclone 互通、相机/雷达 RViz、AprilTag 定位骨架、舵轮桥、EAI HTTP 桥（claim / joint_states / arm&torso command）  
2. **需标定**：`base_link → camera_front` 外参（`sensor_view_real.launch.py` 静态 TF）  
3. **未完成**：吸盘真实 IO；`stack_boxes` 完整 MoveIt 替换为 EAI 轨迹执行（请用 `/eai/arm_command` 逐步迁移）

## 域隔离注意

| 链路 | 中间件 |
|------|--------|
| Linkhou `/driver/*`、本栈导航 | Cyclone，`ROS_DOMAIN_ID=0` |
| Marvin 双臂（EAI 内部） | FastDDS 域 76（仅 Backend/bridge） |
| 本栈 ↔ 臂 | **HTTP `:8800`**（`wheel_robot_hw`），不要在同一进程混两个 Domain |
