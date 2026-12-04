# real_robot_pallet

ROS 2 workspace for palletizing on a **Linkhou real robot + local NX (192.168.254.101)**.

- **Chassis**: Cyclone DDS domain `0` ↔ `192.168.254.100`
- **Arms / torso**: EAI-PX Backend HTTP (default `http://127.0.0.1:8800`, internal domain 76)

## Packages

| Package / path | Role |
|-----------|------|
| `src/driver` | Linkhou `SetMotorCmd` / `MotorsData` messages |
| `src/wheel_robot_apriltag` | Floor-tile AprilTag localization + chassis navigation (`tile_nav_real`) |
| `src/wheel_robot_nav` | Swerve bridge, sensor RViz |
| `src/wheel_robot_hw` | **EAI-PX dual-arm / torso HTTP bridge** (suction cups simulated for now) |
| `src/wheel_robot_stack` | Pallet patterns / `stack_boxes` (still includes a MoveIt sim path; the real robot uses the bridge first) |
| `config/cyclonedds.xml` | **NX NIC `enP1p1s0` config** |
| `tools/` | Environment, build, visualization, localization, EAI bridge |

## Dependencies

- Ubuntu 22.04 + ROS 2 Humble  
- `ros-humble-rmw-cyclonedds-cpp`, `cv_bridge`, OpenCV, NumPy, AprilTag  
- Local `/home/nvidia/cyclonedds.xml`, or the repo copy at `config/cyclonedds.xml`  
- Arms: EAI-PX `deploy/nx/start.sh` has started the Backend

## Build

```bash
cd /home/nvidia/CYM/real_robot_pallet
tools/build.sh
```

## Daily use (source in every terminal first)

```bash
source tools/ros_env_real.sh
```

| Step | Command |
|------|------|
| Sensor RViz | `tools/sensor_view_real.sh` |
| Floor tags ↔ robot RViz (after tile localization) | `tools/tile_view_real.sh` |
| Tile localization | `tools/tile_nav_real.sh` |
| Navigation | `tools/tile_nav_real.sh navigate:=true goals:="C2@0"` |
| Optional head D435 | `tools/tile_nav_real.sh d435_image:=/camera/camera/color/image_raw d435_info:=/camera/camera/color/camera_info` |
| EAI dual-arm bridge | `tools/eai_bridge.sh` |
| Enable arms | `ros2 service call /eai_px_bridge/enable_arms std_srvs/srv/Trigger {}` |
| Send a joint command | `ros2 topic pub --once /eai/arm_command sensor_msgs/msg/JointState "{name: ['Link1_L_joint'], position: [0.0]}"` |

Localization subscribes only to the chassis front camera `/driver/camera/camera_front/image/Data` (Best Effort) by default. Without `camera_info`, it uses the map intrinsics and scales them to the first frame's resolution.

## Real-robot status

1. **Working**: Cyclone connectivity, camera/lidar RViz, AprilTag localization skeleton, swerve bridge, EAI HTTP bridge (claim / joint_states / arm and torso command)  
2. **Needs calibration**: `base_link → camera_front` extrinsics (static TF in `sensor_view_real.launch.py`)  
3. **Not done**: real suction-cup IO; replace the full MoveIt path in `stack_boxes` with EAI trajectory execution (migrate step by step via `/eai/arm_command`)

## Domain isolation

| Link | Middleware |
|------|--------|
| Linkhou `/driver/*`, this stack's navigation | Cyclone, `ROS_DOMAIN_ID=0` |
| Marvin dual arms (inside EAI) | FastDDS domain 76 (Backend/bridge only) |
| This stack ↔ arms | **HTTP `:8800`** (`wheel_robot_hw`). Do not mix two DDS domains in the same process. |
