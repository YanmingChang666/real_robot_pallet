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
| **Daily start (D435 check, then localization)** | `tools/start_tile_nav.sh` (same arguments as `tile_nav_real.sh`) |
| Sensor RViz | `tools/sensor_view_real.sh` |
| Floor tags ↔ robot RViz (after tile localization) | `tools/tile_view_real.sh` |
| Tile localization | `tools/tile_nav_real.sh` |
| Preview a route (robot stays still; RViz shows the wheel tracks, red = on a tag sheet) | `START=pickup tools/preview_route_real.sh "park_west_1;park_far_2"` |
| Navigation | `tools/tile_nav_real.sh navigate:=true goals:="C2@0"` (routes keep the wheels off the tag sheets where possible; `avoid_sheets:=false` for the old routes) |
| Optional head D435 | `tools/tile_nav_real.sh d435_image:=/camera/camera/color/image_raw d435_info:=/camera/camera/color/camera_info` |
| EAI dual-arm bridge | `tools/eai_bridge.sh` |
| Enable arms | `ros2 service call /eai_px_bridge/enable_arms std_srvs/srv/Trigger {}` |
| Send a joint command | `ros2 topic pub --once /eai/arm_command sensor_msgs/msg/JointState "{name: ['Link1_L_joint'], position: [0.0]}"` |

Localization subscribes only to the chassis front camera `/driver/camera/camera_front/image/Data` (Best Effort) by default. Without `camera_info`, it uses the map intrinsics and scales them to the first frame's resolution.

## Floor-tag map (v1 / v2)

All real-robot scripts (`tile_nav_real`, `tile_view_real`, `preview_route_real`, `calibrate_d435`)
load the same map, chosen by `tools/use_tag_map.sh`:

| Map | File | Sheets |
|---|---|---|
| v1 (default) | `maps/wheel_robot_floor_tags_1x1.json` | original layout, every sheet in its tile's top-left corner |
| v2 | `maps/wheel_robot_floor_tags_1x1_v2.json` | wheels-off-paper layout: `docs/apriltag_print/layout_plan_1x1_v2_A4.pdf` in the sim repo (16 stay, 15 move, spares 131-133 added) |

1. Try v2 without moving the robot: `TAG_MAP=v2 START=pickup tools/preview_route_real.sh "park_west_1;pickup"`.
2. Re-tape the floor (page 2 of the v2 layout PDF), then `tools/use_tag_map.sh v2`.
3. `tools/calibrate_d435.sh check`, then drive slowly at first.

The map must match the sheets on the floor; `tools/use_tag_map.sh v1` switches back.
`TAG_MAP=v1|v2|path.json` in front of one command overrides the choice for that run.

## Head D435 calibration

The D435 rides on the waist (`waist_yaw_Link`), so its pose on `base_link` changes with lift / pitch / yaw.
The calibration finds its fixed mount on `waist_yaw_Link`, using the chassis camera (whose pose on the
chassis is known) as the reference. Localization then places the D435 from the torso joints for every image.

**One-off setup**
1. Print `docs/calib_tags_A4.pdf` at 100 % (check the 100 mm bar). Page 1 shows where the sheets go:
   wall sheets 400–403 standing on the floor against a wall, floor sheets 410–415 in front of them.
   Pick a corner where they can stay; they must not move between calibrations.
2. Chassis camera lens (the Linkhou driver has no `camera_info`): `tools/calibrate_d435.sh lens` with a
   printed checkerboard (`BOARD_SIZE=8x6 BOARD_SQUARE=0.025` by default) → `calib/front_cam.yaml`.
3. `tools/calibrate_d435.sh calibrate` with both cameras and `tools/eai_bridge.sh` running. Drive the chassis
   between stops facing the wall, 0.9–1.5 m away, sideways ±0.2 m, turned up to ±15°; stop ~2 s at each.
   Captures are automatic and the node prints what is still missing. Vary the waist between stops, or pass
   `-p torso_offsets:="0.03,0,0;0,-0.05,0;0,0,0.12"` to step it automatically at each stop.
   It solves at 24 captures (Ctrl-C solves early) and writes `calib/d435_calib.json`.

**Every day** – `tools/start_tile_nav.sh`: park facing the wall 0.9–1.4 m away first. It runs
`tools/calibrate_d435.sh check` (~30 s: both cameras must place the chassis within 10 mm / 0.3°), then starts
`tile_nav_real.sh` with the calibration. If the check fails it offers to recalibrate.
`SKIP_D435_CHECK=1 tools/start_tile_nav.sh` skips the check.

**While the torso moves (palletizing)** – run `tools/embodied_joints.sh` so the waist joints are on
`/joint_states`. Localization reads the joints at each D435 image's stamp, and uses a D435 image only when
the torso was still for 0.3 s before it (`d435_still_window`, `d435_still_deg`, `d435_still_mm`). Otherwise its
tags show as "torso moving" in `/apriltag/status`, and the chassis camera and wheel odometry hold the pose.
For arm targets use `/apriltag/pallet_waist`: the pallet centre in `waist_yaw_Link`, where the arms are mounted
too. It comes from the camera mount alone, so torso joint errors and chassis localization do not enter it.
Look at the pallet with the torso still before each place.

| File | Content |
|------|---------|
| `calib/d435_calib.json` | mount `waist_yaw_Link → d435_optical`, held-out agreement, joint ranges covered, tag poses |
| `calib/front_cam.yaml` | chassis camera lens |
| `calib/captures/` | raw captures (`tools/calibrate_d435.sh solve` re-solves the last session) |
| `calib/history/` | previous calibrations |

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
