# real_robot_pallet

ROS 2 workspace for palletizing on a **Linkhou real robot + local NX (192.168.254.101)**.

- **Chassis**: Cyclone DDS domain `0` ↔ `192.168.254.100`
- **Arms / waist / lift**: W1 drivers on FastRTPS domain `21`; `tools/w1_joint_bridge.sh` republishes them as `/joint_states` on domain `0`

## Packages

| Package / path | Role |
|-----------|------|
| `src/driver` | Linkhou `SetMotorCmd` / `MotorsData` messages |
| `src/wheel_robot_apriltag` | Floor-tile AprilTag localization + chassis navigation (`tile_nav_real`) |
| `src/wheel_robot_nav` | Swerve bridge, sensor RViz |
| `src/wheel_robot_hw` | Read-only W1 arm, waist, and lift → `/joint_states` |
| `src/wheel_robot_stack` | Pallet patterns / `stack_boxes` (still includes a MoveIt sim path; the real robot uses the bridge first) |
| `config/cyclonedds.xml` | **NX NIC `enP1p1s0` config** |
| `tools/` | Environment, build, visualization, localization, W1 joint bridge |

## Dependencies

- Ubuntu 22.04 + ROS 2 Humble  
- `ros-humble-rmw-cyclonedds-cpp`, `cv_bridge`, OpenCV, NumPy, AprilTag  
- Local `/home/nvidia/cyclonedds.xml`, or the repo copy at `config/cyclonedds.xml`  
- Arms, waist, and lift: the W1 drivers in `~/w1-deploy` are already publishing `/W1/arm/state` and `/W1/body/state`
- **Arm joint limits: the vendor's `ccs_m6_40.MvKDCfg`** (J1/J3/J5 ±170°, J2 ±120°, J4 −145…+60°, J6 ±60°, J7 ±90°, 180 °/s, and |J7| + 1.025·|J6| ≤ 110.5°). The URDF, `wheel_robot_nav/arm_limits.py` and `stack_boxes` (IK filter) use them; `w1_joint_bridge` passes the controller's degrees through unchanged, so URDF joint values are the controller's J1..J7 in radians. MoveIt here uses `wheel_robot_moveit_config` from the simulation workspace: rebuild it there after a limit change.
- **Lift lower limit in the W1 driver: 20 mm above the lift zero** (`height_mm >= lift_zero_mm + 20`). Lower, the column hits the frame. The URDF (`linear_Link` lower 0.02 m) and `wheel_robot_stack` (`LIFT_MIN`) already stop there, but only the W1 driver can stop the real lift. `w1_joint_bridge` warns if the measured lift goes below the stop.
- End effector, on each wrist: arm flange (`tool0`) → 44 mm force/torque sensor (`urdf/torque_sensor/torque_sensor.urdf.xacro`) → four-cup vacuum gripper (`urdf/vacuum/vacuum_gripper.urdf.xacro`). Seal face 0.1858 m from the flange (`suction_tcp_L` / `suction_tcp_R`).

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
| Arm, waist, and lift in RViz | `tools/w1_joint_bridge.sh` |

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

The D435 rides on the waist (`waist_yaw_Link`). The calibration finds its fixed mount on `waist_yaw_Link`,
using the chassis camera (whose pose on the chassis is known) as the reference. The waist is **not** moved:
only the chassis drives (forward/back, sideways, turning) between 12 stations in front of a wall. The result
is exact at the waist pose used (also saved as `base_T_d435`); other waist poses rely on the URDF torso chain.

**One-off setup**
1. Baseboard: the layout assumes 100 mm high, 15 mm thick. Different? Run
   `python3 src/wheel_robot_apriltag/wheel_robot_apriltag/calib_layout.py --baseboard-height H --baseboard-thickness T`,
   `tools/build.sh`, and print matching sheets from the sim repo (`tools/make_calib_sheets.py`).
2. Print `docs/calib_tags_A4.pdf` at 100 % (check the 100 mm bar): 2 wall + 2 floor sheets, nothing to measure.
   Wall sheets 400 / 401: flat on the wall, bottom edge resting on the baseboard, centres 500 mm apart.
   Floor sheets 410 / 411: arrow edge butted against the baseboard, straight below the wall sheets.
   They must not move between calibrations.
3. Chassis camera lens (the Linkhou driver has no `camera_info`): `tools/calibrate_d435.sh lens` with a
   printed checkerboard (`BOARD_SIZE=8x6 BOARD_SQUARE=0.025` by default) → `calib/front_cam.yaml`.
4. `tools/calibrate_d435.sh calibrate` with both cameras and `tools/w1_joint_bridge.sh` running. Put the robot
   facing the wall, base_link ~1.2 m away. The node prints how far to move / turn to the next station; stop
   there, capture is automatic. Or `DRIVE=1 tools/calibrate_d435.sh calibrate`: the node drives itself on
   `/move/ManualMoveCmd` (manual mode, parking off; ≤ 5 cm/s), closed loop on the wall tags, and stops when it
   loses them. Keep the e-stop in hand the first time. It solves after the 12 stations (Ctrl-C solves early)
   and writes `calib/d435_calib.json` (held-out check: both cameras within 10 mm / 0.3°). Run from a
   terminal, the RViz window then stays up in watch mode with the new result (Ctrl-C ends; `WATCH_AFTER=0` skips).
5. `tools/calibrate_d435.sh watch` (any time, also while `tile_nav_real` runs: the view has its own TF tree on
   `/calib_view/tf`): move only the chassis, and stop ~3 s facing the wall to measure. In RViz:
   - above the wall: **PASS / OVER** with the two cameras' disagreement at the last stop (green / red), a hint line
     (what to do next, or median / max over the stops), and two bars (position, heading) that reach the white
     tick at the limit (10 mm / 0.3°);
   - on the floor: the chassis outline from the chassis camera (white) and from the D435 (yellow), and an arrow
     for their difference drawn ×20; in `calibrate`, the stations (green done, blue next, grey left);
   - tags green when both cameras see them, orange when one does; rays pink (chassis camera) and yellow (D435).
   The full numbers (calibration, live `base_link → d435_optical`, tag distances) go to the terminal at every stop
   and to `/calib/accuracy`.

**Calibrated with the embodiedStation tool instead?** Put `agv_camera_calib.json`, `head_camera_calib.json`
and `stereo_camera_excalib.json` in `calib/` and run `python3 tools/import_stereo_calib.py --waist LIFT,PITCH,YAW`
(waist joints when the stereo images were taken; default `0,0,0`). It writes `front_cam.yaml`, `d435_cam.yaml`
and `d435_calib.json` (the D435 = the map's chassis camera pose × the stereo transform); `tile_nav_real.sh`,
`calibrate_d435.sh watch` and `check` then use them. Confirm with `watch` before driving.

**Every day** – `tools/start_tile_nav.sh`: park facing the wall 1.1–1.5 m away first. It runs
`tools/calibrate_d435.sh check` (~30 s: both cameras must place the chassis within 10 mm / 0.3°), then starts
`tile_nav_real.sh` with the calibration. If the check fails it offers to recalibrate.
`SKIP_D435_CHECK=1 tools/start_tile_nav.sh` skips the check.

**While the torso moves (palletizing)** – run `tools/w1_joint_bridge.sh` so the waist joints are on
`/joint_states`. Localization reads the joints at each D435 image's stamp, and uses a D435 image only when
the torso was still for 0.3 s before it (`d435_still_window`, `d435_still_deg`, `d435_still_mm`). Otherwise its
tags show as "torso moving" in `/apriltag/status`, and the chassis camera and wheel odometry hold the pose.
For arm targets use `/apriltag/pallet_waist`: the pallet centre in `waist_yaw_Link`, where the arms are mounted
too. It comes from the camera mount alone, so torso joint errors and chassis localization do not enter it.
Look at the pallet with the torso still before each place.

| File | Content |
|------|---------|
| `calib/d435_calib.json` | mount `waist_yaw_Link → d435_optical`, `base_T_d435` at the calibrated waist pose, held-out agreement, chassis tilt on the floor, tag poses |
| `calib/front_cam.yaml` | chassis camera lens |
| `calib/captures/` | raw captures (`tools/calibrate_d435.sh solve` re-solves the last session) |
| `calib/history/` | previous calibrations |

## Arm base at a stop

After the navigator arrives: measure the chassis, let your own program move the
lift / waist to the working posture, then read where each arm base is.

```bash
# 1) precise stop measurement (settles, 8 frames, D435 tilt)
ros2 run wheel_robot_apriltag apriltag_stop_localize --ros-args \
    -p front_camera_yaml:=$PWD/calib/front_cam.yaml -p d435_calib:=$PWD/calib/d435_calib.json \
    -p stop_tags_file:=$PWD/calib/stop_tags.json -p base_z:=0.040
# 2) arm bases (and end-effector targets of the stop in each base frame)
ros2 run wheel_robot_stack arm_base --ros-args -p targets_file:=$PWD/calib/arm_targets.yaml
# at the stop
ros2 topic pub --once /apriltag/localize_stop std_msgs/msg/String "{data: pickup}"
#    ... your program moves the waist; arm_base waits for it to settle, measures
#    the stop again at that posture, then publishes:
ros2 topic echo /arm_base/state      # JSON: chassis, torso, arms.L / arms.R (xyz, quat, rpy, matrix, targets)
```

`/arm_base/left` / `/arm_base/right` (PoseStamped in `world`) and TF `world` ->
`left_arm_base` / `right_arm_base` carry the same. The arm base is the frame of
`Link1_L_joint` / `Link1_R_joint` at zero on `waist_yaw_Link`; give the vendor
controller's base frame as `arm_base_offset_L` if it differs. Offline:

```bash
ros2 run wheel_robot_stack arm_base --measured 0.062,-1.620,-0.01 --torso 189,-22.92,0 \
    --target 0.62,-1.55,0.70,180,0,30
```

## Check computed joints quickly (no Isaac)

`retarget_stack` writes `retarget_out/<stop>_<time>.yaml`. `tools/pose_check.sh` puts the robot
straight at that stop with those joints and checks limits and clearances (links, the carried
carton, the stand / pallet / riser / cartons already placed), also along each joint move:

```bash
colcon build --packages-select robot_description        # once, for the meshes
tools/pose_check.sh                                      # newest retarget_out file: report
tools/pose_check.sh retarget_out/park_far_2_<time>.yaml --view    # + RViz, Enter = next state
tools/pose_check.sh --stop park_east_4 --measured=1.0961,0.3652,179.4 --view   # compute here
```

## Real-robot status

1. **Working**: Cyclone connectivity, camera/lidar RViz, AprilTag localization skeleton, swerve bridge, W1 joint feedback on `/joint_states`  
2. **Needs calibration**: `base_link → camera_front` extrinsics (static TF in `sensor_view_real.launch.py`)  
3. **Not done**: real vacuum-gripper IO; commanding the real arms from `stack_boxes`

## Domain isolation

| Link | Middleware |
|------|--------|
| Linkhou `/driver/*`, this stack's navigation | Cyclone, `ROS_DOMAIN_ID=0` |
| W1 arm and body drivers | FastRTPS, `ROS_DOMAIN_ID=21` |
| This stack ↔ arm, waist, lift | `tools/w1_joint_bridge.sh` reads domain 21 and publishes `/joint_states` on domain 0. One process does not mix the two middlewares. |
