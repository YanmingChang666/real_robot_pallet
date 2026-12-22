# Tile navigation: interface for task scheduling

中文：[navigation_interface_zh.md](navigation_interface_zh.md)

The tile navigator (`apriltag_tile_navigate`, package `wheel_robot_apriltag`) drives the
chassis to a named stop, a floor tile or a world coordinate, using the AprilTag localizer.
A scheduler talks to it with three ROS 2 topics:

- it sends a goal on `/apriltag/goto_name`;
- it gets JSON events back on `/apriltag/nav_status`;
- it can cancel on `/apriltag/nav_cancel`.

This document is the contract for those topics. [`tools/nav_client.py`](../tools/nav_client.py)
implements it and can be imported directly.

## 1. Quick start

```bash
# On the robot, from the workspace root
tools/real_run.sh                       # bring up localization, web view, navigator; drive to pickup
unset ROS_DOMAIN_ID; source tools/ros_env_real.sh   # domain 0, CycloneDDS: needed by every client below
python3 tools/nav_client.py park_west_1 C2@90 pickup   # run goals in order, stop at the first failure
tools/real_run.sh cancel                # cancel the running goal and everything queued
```

From Python, inside your own node:

```python
import sys, threading
import rclpy
from rclpy.executors import SingleThreadedExecutor
sys.path.insert(0, "tools")             # or copy tools/nav_client.py next to your scheduler
from nav_client import NavClient

rclpy.init()
node = rclpy.create_node("scheduler")
nav = NavClient(node)
executor = SingleThreadedExecutor()
executor.add_node(node)
threading.Thread(target=executor.spin, daemon=True).start()

assert nav.wait_ready(10.0), "navigator not running"
goal_id = nav.send("park_west_1")       # optional second argument: your own id
result = nav.wait(goal_id, timeout=300.0)
if result is None:                      # no answer in time
    nav.cancel(goal_id)
elif result["event"] != "arrived":
    print("navigation failed:", result["event"], result.get("reason"))
```

## 2. Before sending goals

| Requirement | How to check |
|---|---|
| The stack is up: localizer and navigator. `tools/real_run.sh` starts both. | `/apriltag/goto_name` has a subscriber and `/apriltag/nav_status` has a publisher (`NavClient.ready()`). |
| The navigator has localized. It waits up to 30 s for `/apriltag/odom`, which starts after the first tag fix, and **exits** if none comes. | Until then it accepts goals and queues them but does not drive. `tools/real_run.sh` only reports ready after the first goal (`pickup`) arrived. |
| Your process is on ROS domain 0 with CycloneDDS. | `unset ROS_DOMAIN_ID; source tools/ros_env_real.sh`. The script sets CycloneDDS, and domain 0 only when `ROS_DOMAIN_ID` is not already set (the W1 driver terminal uses 21). |
| Only one navigator runs. | `tools/real_run.sh` stops old navigators before it starts one. Two navigators would both drive. |
| The floor-tag map matches the sheets taped on the floor. | `tools/use_tag_map.sh` shows the choice (v1 by default); `TAG_MAP=v2 tools/real_run.sh` overrides it for one run. |

Speed on the real robot follows `manual_max_linear` (default 0.15 m/s). Change it, and any
other navigator parameter, at bringup:
`NAV_PARAMS="manual_max_linear:=0.25 dwell:=4.0" tools/real_run.sh`.

## 3. Coordinates and goals

All goals are in the `world` frame. x and y are in metres; yaw is in degrees,
with 0 facing +x and 90 facing +y (counter-clockwise positive).

The floor is 6 × 6 tiles of 0.8 m, from (-2.4, -2.4) to (2.4, 2.4):

- columns **A–F** run along +x;
- rows **1–6** run along +y;
- the centre of A1 is (-2.0, -2.0), and the centre of F6 is (2.0, 2.0).

### Goal text

| Form | Example | Meaning |
|---|---|---|
| Stop name | `pickup`, `park_west_1` | A stop from the map (table below): position and heading. |
| Tile | `C2` | Tile centre. The heading stays what the chassis has when it gets there. |
| Tile with heading | `C2@90` | Tile centre, ending at a 90° heading. |
| Coordinates | `1.2,0.5` or `1.2,0.5,90` | World metres, optionally with an end heading in degrees. Commas or spaces both work. |

Tile letters are case-insensitive. The navigator normalizes the name it reports in `goal`:
`c2@090` is reported as `C2@90`. The `request` field always echoes the text exactly as sent.

### Named stops

v1 and v2 maps list the same stops. The numbers are `cell.stops` in
`maps/wheel_robot_floor_tags_1x1*.json` (metres; yaw converted from radians):

| Stop | x (m) | y (m) | yaw (°) |
|---|---:|---:|---:|
| `pickup` | 0.054 | -1.6 | 0 |
| `park_west_1` | -1.075 | 0.37 | 0 |
| `park_west_9` | -1.075 | 0.0 | 0 |
| `park_west_5` | -1.075 | -0.37 | 0 |
| `park_east_4` | 1.0925 | 0.37 | 180 |
| `park_east_10` | 1.0925 | 0.0 | 180 |
| `park_east_8` | 1.0925 | -0.37 | 180 |
| `park_far_2` | -0.16 | 1.0325 | -90 |
| `park_far_3` | 0.16 | 1.0325 | -90 |
| `park_near_6` | -0.16 | -1.0325 | 90 |
| `park_near_11` | 0.0 | -1.0325 | 90 |
| `park_near_7` | 0.16 | -1.0325 | 90 |

The v3 stack uses five of these for placing, the same parks on every layer.
[`seven_v3_layer1_place_poses.yaml`](../src/wheel_robot_stack/config/seven_v3_layer1_place_poses.yaml)
is layer 1. Send the `park` name. The slot name is not a navigator goal.

| Slot | Slot name | Send | x (m) | y (m) | yaw (°) |
|---:|---|---|---:|---:|---:|
| 1 | `strip_far` | `park_west_1` | -1.075 | 0.37 | 0 |
| 2 | `strip_mid` | `park_west_9` | -1.075 | 0.0 | 0 |
| 3 | `strip_near` | `park_west_5` | -1.075 | -0.37 | 0 |
| 4 | `block_far_in` | `park_far_2` | -0.16 | 1.0325 | -90 |
| 5 | `block_far_out` | `park_far_3` | 0.16 | 1.0325 | -90 |

Picking is still `pickup`. That file does not list it. East and near parks stay
on the map; this plan does not drive to them. The `dock` in the YAML is the
pose the arm poses were taught at, and it matches the map stop.

The map file is the source of truth for what the navigator will drive to.
To list the stops of the active map:

```bash
python3 -c "from wheel_robot_apriltag.tile_map import TileMap; import sys, math
m = TileMap(sys.argv[1]); [print(k, s['x'], s['y'], round(math.degrees(s['yaw']))) for k, s in sorted(m.stops.items())]" \
  maps/wheel_robot_floor_tags_1x1.json
```

## 4. Topics

All topics use the default QoS: reliable, volatile, keep last 10. **Nothing is latched.**
Subscribe to `/apriltag/nav_status` before you send a goal, or you can miss its answer.

| Topic | Type | Direction | Content |
|---|---|---|---|
| `/apriltag/goto_name` | `std_msgs/String` | to navigator | One goal: plain goal text, or JSON with an id (§5). |
| `/apriltag/nav_cancel` | `std_msgs/String` | to navigator | What to cancel (§6). |
| `/apriltag/nav_status` | `std_msgs/String` | from navigator | One JSON event per message (§7). |
| `/apriltag/goto` | `geometry_msgs/PoseStamped` | to navigator | A pose goal in `world`. Its events have no id, so prefer `goto_name` with coordinates. |
| `/apriltag/arrived` | `geometry_msgs/PoseStamped` | from navigator | Pose estimate at each arrival (same moment as the `arrived` event). |
| `/apriltag/goal`, `/apriltag/path` | `PoseStamped`, `nav_msgs/Path` | from navigator | The current goal and planned route, for display. |
| `/apriltag/odom` | `nav_msgs/Odometry` | from localizer | Current pose estimate and covariance, for monitoring. |

## 5. Sending a goal

Send either plain text or a JSON object:

```text
park_west_1
{"goal": "park_west_1", "id": "job-17"}
```

- `goal` (required): goal text as in §3.
- `id` (optional): a string or number, returned as a string in every event about this goal.
  Use one unique id per goal. Without an id, you can only match events by `request`.
- While a goal with some id is still queued or running, a second goal with that id is
  rejected with `"duplicate": true` and the first goal carries on. This makes resending
  safe: if you are not sure a goal arrived, send it again with the same id.

The navigator answers every message, and that is the only way to know it was received:
- `accepted`: the goal is queued;
- `rejected`: the message did not queue anything.

```bash
# From the shell
ros2 topic pub --once /apriltag/goto_name std_msgs/msg/String '{data: "{\"goal\": \"C2@90\", \"id\": \"t1\"}"}'
tools/real_run.sh goto C2@90            # plain text; waits for the result (exit 0 on arrived, 1 otherwise)
```

## 6. Cancelling

Publish on `/apriltag/nav_cancel`:

| Data | Cancels |
|---|---|
| `""`, `all` or `*` | The running goal and every queued goal. |
| an id | The goal with that id. |
| goal text or name | Every goal whose `request` (as sent) or `goal` (normalized name) matches. |

Matching ignores case and surrounding spaces.

The navigator answers with:
- one `cancelled` event per goal, where `was` is `queued` or `running`;
- or one `cancel_unmatched` event if nothing matched.

A cancelled running goal stops its wheels within one control tick plus the stop sequence. That took about 0.5 s in testing, plus whatever the chassis needs to brake. The next queued goal then starts.

> Cancelling is a normal stop, not an emergency stop. The hardware e-stop is the only way to stop the wheels immediately.

If a cancel arrives just as the goal finishes, the goal's own final event (for example
`arrived`) is the answer and no `cancelled` event is sent.

```bash
tools/real_run.sh cancel           # everything
tools/real_run.sh cancel job-17    # one goal
```

## 7. Events on `/apriltag/nav_status`

Each message is one JSON object. Every event about a goal carries these four fields:

| Field | Type | Meaning |
|---|---|---|
| `event` | string | The event type (table below). |
| `goal` | string | Goal name, normalized: `C2@90`, `pickup`, `pose (x, y)` for `/apriltag/goto`. |
| `request` | string or null | The goal text exactly as sent, or null for `/apriltag/goto`. |
| `id` | string or null | The id you sent, or null. |

| Event | When | Extra fields | Final? |
|---|---|---|---|
| `accepted` | The goal is queued. | `ahead`: goals that will run before it (queued plus running). | no |
| `started` | The goal starts: planning and driving. | — | no |
| `arrived` | The chassis is at the goal. | `goal_pose` [x, y, yaw_rad], `estimate` [x, y, yaw_rad], `paper_m_planned`, `paper_m_estimated`, `sheets` | **yes** |
| `failed` | The goal was started but cannot be finished. | `reason` | **yes** |
| `cancelled` | The goal was cancelled (§6). | `was`: `queued` or `running`; `estimate` when it was running | **yes** |
| `rejected` | The message did not queue a goal. | `reason`; `duplicate: true` when the id is already queued or running | **yes**, except a duplicate |
| `planned` | Dry run only (`execute:=false`): the route was planned and not driven. | `goal_pose`, `paper_m_planned`, `sheets` | yes |
| `cancel_unmatched` | A cancel matched no goal. | `target` (no goal fields) | — |
| `done` | Every goal from the `goals` launch parameter has finished. Goals sent on topics never produce it. | (no goal fields) | — |

Order of events for one goal:

```text
accepted → started → arrived | failed | cancelled(was=running)
accepted → cancelled(was=queued)
rejected
```

**A rejected duplicate is not that goal's result.** A `rejected` event with `"duplicate": true`
answers the repeated message only; the original goal with that id is still on its way.
`NavClient` ignores these events.

Examples:

```json
{"event": "accepted", "goal": "park_east_10", "request": "park_east_10", "id": "j1", "ahead": 0}
{"event": "started", "goal": "park_east_10", "request": "park_east_10", "id": "j1"}
{"event": "arrived", "goal": "pickup", "request": "pickup", "id": "j2", "goal_pose": [0.054, -1.6, 0.0], "estimate": [0.054, -1.6, 0.0], "paper_m_planned": 0.0, "paper_m_estimated": 0, "sheets": []}
{"event": "cancelled", "goal": "park_east_10", "request": "park_east_10", "id": "j1", "was": "running", "estimate": [0.054, -1.6, 0.0]}
{"event": "rejected", "goal": "C9", "request": "C9", "id": "t3", "reason": "tile C9 is outside the 6 x 6 floor"}
{"event": "rejected", "goal": "C2", "request": "C2", "id": "j2", "duplicate": true, "reason": "id 'j2' is already queued or running"}
{"event": "cancel_unmatched", "target": "nope"}
```

`arrived` means the localizer's own estimate is within `final_pos_tol` (2 cm) and `final_yaw_tol`
(0.03 rad ≈ 1.7°) of the goal. `estimate` is that estimate, not a ground-truth measurement.
`paper_m_*` and `sheets` report how far the wheels rolled over the tag sheets on the floor.
They are monitoring data and do not change the result.

### Failure reasons

| Event | `reason` begins with | Cause | What the scheduler should do |
|---|---|---|---|
| `rejected` | `cannot read goal …` | Unknown stop name or bad syntax. The reason lists the valid stops. | Fix the request; don't retry as is. |
| `rejected` | `tile … is outside the 6 x 6 floor` | Tile letter or row out of range. | Fix the request. |
| `rejected` | `goal message looks like JSON but does not parse`, `goal message JSON …` | Malformed JSON. | Fix the sender. |
| `rejected` + `duplicate` | `id '…' is already queued or running` | The id is already in use. | Keep waiting for the original goal. |
| `failed` | `goal … puts the chassis on an obstacle` | The goal overlaps the pallet, cartons or stand. | Choose another goal. |
| `failed` | `no route to …`, `the goal is blocked at this heading`, `no free path at this heading` | No collision-free axis-aligned route, or no room to turn. | Try another heading or an intermediate goal. |
| `failed` | `drive loop gave up` | The chassis made no progress: localization lost, chassis fault, or something in the way. | Check the robot (web view, logs) before retrying once. |

## 8. Execution semantics

- **One goal at a time, in arrival order.** A new goal never preempts the running one; cancel first if you need that.
- **Routes** follow the floor axes, keep clear of the pallet, cartons and stand from the map,
  and keep the wheels off the tag sheets where possible. **There is no live obstacle detection:**
  anything not on the map is not avoided.
- **Tag checkpoints:** the chassis may pause, for up to `checkpoint_wait` (3 s), for a fresh tag fix
  before the route is planned and at the goal before final positioning. Pauses are skipped
  while the localizer's uncertainty is below 1.5 cm / 1°.
- **After `arrived`** the navigator waits `dwell` seconds (1 s by default) before starting the next goal.
- **Timing:** at 0.15 m/s, crossing the floor takes about a minute, plus checkpoints and final positioning.
  A per-goal timeout of 300 s (what `tools/seven_run.py` uses) is generous. On timeout, cancel the goal
  so it doesn't move later unexpectedly.
- **Restart:** the queue lives in the navigator process. If it restarts (`tools/real_run.sh stop`, crash),
  queued and running goals are lost **without** any event. Detect this by timeout, or by
  `/apriltag/nav_status` losing its publisher, and resend.
- **Stopping the stack** (`tools/real_run.sh stop`) stops the navigator and with it any goal.

## 9. Writing a scheduler: checklist

1. `unset ROS_DOMAIN_ID; source tools/ros_env_real.sh`, then create your node and subscribe to `/apriltag/nav_status`.
2. Wait until the navigator listens and publishes (`NavClient.wait_ready`), so no event is missed.
3. Send each goal as JSON with a unique `id`.
4. Expect `accepted` (or `rejected`) within about a second. If neither comes, check the navigator is running and
   up to date (older builds don't understand JSON goals and never send `accepted`).
5. Wait for the final event with your id: `arrived`, `failed`, `cancelled` or `rejected` (ignore `duplicate`).
6. On timeout, publish your id on `/apriltag/nav_cancel` and wait briefly for `cancelled`.
7. Hand off to the arm only on `arrived`. `retarget_stack` already listens for `arrived` on its own.

`tools/seven_run.py` is a complete example of steps 1–7. For the v3 layout:

```bash
tools/seven_run.sh --plan src/wheel_robot_stack/config/seven_v3_place_poses.yaml --layers 1-9
```

Each carton is `pickup`, then that slot's `park` from `seven_v3_layer<N>_place_poses.yaml`.
Layer 1's five parks are the table in §3. It coordinates each arrival with `retarget_stack` and the arm.

## 10. Source files

| File | What it holds |
|---|---|
| `src/wheel_robot_apriltag/wheel_robot_apriltag/tile_navigate.py` | The navigator node, its parameters and events. |
| `src/wheel_robot_apriltag/wheel_robot_apriltag/nav_queue.py` | Queue, request parsing and cancel rules (unit-tested in `test/test_nav_queue.py`). |
| `src/wheel_robot_apriltag/wheel_robot_apriltag/tile_map.py` | Goal parsing, stops, tiles, route planning. |
| `tools/nav_client.py` | Client library and CLI. |
| `tools/real_run.sh` | Bringup, `goto`, `cancel`, `stop`, `url`. |
| `src/wheel_robot_stack/config/seven_v3_layer1_place_poses.yaml` | v3 layer 1: slot name, the `park` to send, and the dock the arm poses were taught at. |
