# 地砖导航：任务调度接口

English: [navigation_interface.md](navigation_interface.md)

地砖导航（`apriltag_tile_navigate`，包 `wheel_robot_apriltag`）借助 AprilTag 定位，
把底盘开到一个命名点位、一块地砖或一个世界坐标。
调度器通过三个 ROS 2 话题与它通信：

- 在 `/apriltag/goto_name` 上发送目标；
- 在 `/apriltag/nav_status` 上收回 JSON 事件；
- 在 `/apriltag/nav_cancel` 上取消。

本文是这些话题的约定。[`tools/nav_client.py`](../tools/nav_client.py)
实现了该约定，可以直接导入。

## 1. 快速开始

```bash
# 在机器人上，从工作区根目录
tools/real_run.sh                       # 拉起定位、网页视图、导航，并开到 pickup
unset ROS_DOMAIN_ID; source tools/ros_env_real.sh   # 域 0、CycloneDDS：下面每个客户端都需要
python3 tools/nav_client.py park_west_1 C2@90 pickup   # 按顺序执行目标，遇到第一个失败就停
tools/real_run.sh cancel                # 取消正在执行的目标，以及队列里的全部目标
```

在你自己的节点里用 Python：

```python
import sys, threading
import rclpy
from rclpy.executors import SingleThreadedExecutor
sys.path.insert(0, "tools")             # 或把 tools/nav_client.py 复制到调度器旁边
from nav_client import NavClient

rclpy.init()
node = rclpy.create_node("scheduler")
nav = NavClient(node)
executor = SingleThreadedExecutor()
executor.add_node(node)
threading.Thread(target=executor.spin, daemon=True).start()

assert nav.wait_ready(10.0), "navigator not running"
goal_id = nav.send("park_west_1")       # 第二个参数可选：你自己的 id
result = nav.wait(goal_id, timeout=300.0)
if result is None:                      # 超时没有应答
    nav.cancel(goal_id)
elif result["event"] != "arrived":
    print("navigation failed:", result["event"], result.get("reason"))
```

## 2. 发目标之前

| 条件 | 如何确认 |
|---|---|
| 栈已起来：定位和导航。`tools/real_run.sh` 会同时启动两者。 | `/apriltag/goto_name` 有订阅者，且 `/apriltag/nav_status` 有发布者（`NavClient.ready()`）。 |
| 导航已经定位成功。它最多等 30 秒 `/apriltag/odom`（第一次标签定位成功后才开始发布），一直没有就**退出**。 | 在此之前它会接受目标并排队，但不会开。`tools/real_run.sh` 要等第一个目标（`pickup`）到达后才报告就绪。 |
| 你的进程在 ROS 域 0 上，并使用 CycloneDDS。 | `unset ROS_DOMAIN_ID; source tools/ros_env_real.sh`。脚本会设置 CycloneDDS；只有在 `ROS_DOMAIN_ID` 尚未设置时才会设为域 0（W1 驱动终端用的是 21）。 |
| 只运行一个导航。 | `tools/real_run.sh` 启动前会停掉旧的导航。两个导航会同时开车。 |
| 地面标签地图与贴在地上的标签纸一致。 | `tools/use_tag_map.sh` 显示当前选择（默认 v1）；`TAG_MAP=v2 tools/real_run.sh` 只对这一次运行改用地图。 |

真机速度由 `manual_max_linear` 决定（默认 0.15 m/s）。启动时改它，以及其他任何导航参数：
`NAV_PARAMS="manual_max_linear:=0.25 dwell:=4.0" tools/real_run.sh`。

## 3. 坐标与目标

所有目标都在 `world` 坐标系。x、y 单位是米；偏航角单位是度，
0 朝向 +x，90 朝向 +y（逆时针为正）。

地面是 6 × 6 块、每块 0.8 m 的地砖，范围从 (-2.4, -2.4) 到 (2.4, 2.4)：

- 列 **A–F** 沿 +x；
- 行 **1–6** 沿 +y；
- A1 的中心是 (-2.0, -2.0)，F6 的中心是 (2.0, 2.0)。

### 目标文本

| 形式 | 例子 | 含义 |
|---|---|---|
| 点位名 | `pickup`、`park_west_1` | 地图里的点位（下表）：位置和朝向。 |
| 地砖 | `C2` | 地砖中心。到达时保持底盘当时的朝向。 |
| 带朝向的地砖 | `C2@90` | 地砖中心，结束时朝向 90°。 |
| 坐标 | `1.2,0.5` 或 `1.2,0.5,90` | 世界坐标（米），可选带结束朝向（度）。逗号或空格都可以。 |

地砖字母不区分大小写。导航在 `goal` 里上报的是规范化后的名字：
`c2@090` 会上报为 `C2@90`。`request` 字段始终原样回显发出去的文本。

### 命名点位

v1 和 v2 地图上的点位相同。下表数字来自
`maps/wheel_robot_floor_tags_1x1*.json` 的 `cell.stops`（米；偏航角由弧度换算）：

| 点位 | x (m) | y (m) | yaw (°) |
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

v3 码垛每一层放置都用其中五个点，点名相同。
第一层是 [`seven_v3_layer1_place_poses.yaml`](../src/wheel_robot_stack/config/seven_v3_layer1_place_poses.yaml)。
发送 `park` 名字。槽位名不是导航目标。

| 槽位 | 槽位名 | 发送 | x (m) | y (m) | yaw (°) |
|---:|---|---|---:|---:|---:|
| 1 | `strip_far` | `park_west_1` | -1.075 | 0.37 | 0 |
| 2 | `strip_mid` | `park_west_9` | -1.075 | 0.0 | 0 |
| 3 | `strip_near` | `park_west_5` | -1.075 | -0.37 | 0 |
| 4 | `block_far_in` | `park_far_2` | -0.16 | 1.0325 | -90 |
| 5 | `block_far_out` | `park_far_3` | 0.16 | 1.0325 | -90 |

取料仍是 `pickup`。该文件里没有它。东侧和近端点位仍在地图上；这个计划不会开过去。
YAML 里的 `dock` 是机械臂示教时的底盘位姿，与地图点位一致。

导航实际开到哪里，以地图文件为准。
列出当前地图的点位：

```bash
python3 -c "from wheel_robot_apriltag.tile_map import TileMap; import sys, math
m = TileMap(sys.argv[1]); [print(k, s['x'], s['y'], round(math.degrees(s['yaw']))) for k, s in sorted(m.stops.items())]" \
  maps/wheel_robot_floor_tags_1x1.json
```

## 4. 话题

所有话题使用默认 QoS：可靠、易失、保留最近 10 条。**没有任何话题是锁存的。**
先订阅 `/apriltag/nav_status` 再发目标，否则可能错过应答。

| 话题 | 类型 | 方向 | 内容 |
|---|---|---|---|
| `/apriltag/goto_name` | `std_msgs/String` | 发往导航 | 一个目标：纯文本，或带 id 的 JSON（§5）。 |
| `/apriltag/nav_cancel` | `std_msgs/String` | 发往导航 | 要取消什么（§6）。 |
| `/apriltag/nav_status` | `std_msgs/String` | 来自导航 | 每条消息一个 JSON 事件（§7）。 |
| `/apriltag/goto` | `geometry_msgs/PoseStamped` | 发往导航 | `world` 下的位姿目标。它的事件没有 id，所以更建议用带坐标的 `goto_name`。 |
| `/apriltag/arrived` | `geometry_msgs/PoseStamped` | 来自导航 | 每次到达时的位姿估计（与 `arrived` 事件同一时刻）。 |
| `/apriltag/goal`、`/apriltag/path` | `PoseStamped`、`nav_msgs/Path` | 来自导航 | 当前目标和规划路径，供显示用。 |
| `/apriltag/odom` | `nav_msgs/Odometry` | 来自定位 | 当前位姿估计和协方差，供监控用。 |

## 5. 发送目标

发送纯文本或 JSON 对象都可以：

```text
park_west_1
{"goal": "park_west_1", "id": "job-17"}
```

- `goal`（必填）：§3 中的目标文本。
- `id`（可选）：字符串或数字，关于该目标的每个事件里都会以字符串返回。
  每个目标用一个唯一 id。没有 id 时，只能靠 `request` 对上事件。
- 某个 id 的目标还在排队或执行时，再用同一 id 发第二个目标会被拒绝，并带
  `"duplicate": true`，第一个目标继续执行。因此重发是安全的：不确定目标有没有送到时，
  用同一个 id 再发一次。

导航对每条消息都会应答，这是确认收到的唯一办法：

- `accepted`：目标已入队；
- `rejected`：这条消息没有让任何目标入队。

```bash
# 在 shell 里
ros2 topic pub --once /apriltag/goto_name std_msgs/msg/String '{data: "{\"goal\": \"C2@90\", \"id\": \"t1\"}"}'
tools/real_run.sh goto C2@90            # 纯文本；等待结果（arrived 时退出码 0，否则为 1）
```

## 6. 取消

往 `/apriltag/nav_cancel` 发布：

| 数据 | 取消什么 |
|---|---|
| `""`、`all` 或 `*` | 正在执行的目标，以及队列里的每一个目标。 |
| 某个 id | 该 id 对应的目标。 |
| 目标文本或名字 | `request`（发出时的原文）或 `goal`（规范化名字）与之匹配的每一个目标。 |

匹配时忽略大小写和两端空格。

导航的应答是：

- 每个被取消的目标一条 `cancelled` 事件，`was` 为 `queued` 或 `running`；
- 如果什么都没匹配上，则一条 `cancel_unmatched` 事件。

正在执行的目标被取消后，轮子会在一个控制周期加上停车序列内停转。测试中大约 0.5 秒，再加上底盘本身的刹车时间。随后队列里的下一个目标开始。

> 取消是正常停车，不是急停。要让轮子立刻停下，只能用硬件急停。

如果取消恰好在目标完成的同一时刻到达，应答是该目标自己的最终事件（例如
`arrived`），不会再发 `cancelled`。

```bash
tools/real_run.sh cancel           # 全部
tools/real_run.sh cancel job-17    # 一个目标
```

## 7. `/apriltag/nav_status` 上的事件

每条消息是一个 JSON 对象。关于某个目标的每个事件都带这四个字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `event` | string | 事件类型（下表）。 |
| `goal` | string | 规范化后的目标名：`C2@90`、`pickup`；`/apriltag/goto` 则为 `pose (x, y)`。 |
| `request` | string 或 null | 发出去的目标文本原样；`/apriltag/goto` 则为 null。 |
| `id` | string 或 null | 你发出的 id，或 null。 |

| 事件 | 何时 | 额外字段 | 是否终态 |
|---|---|---|---|
| `accepted` | 目标已入队。 | `ahead`：排在它前面、将先执行的目标数（排队的加上正在执行的）。 | 否 |
| `started` | 目标开始：规划并行驶。 | — | 否 |
| `arrived` | 底盘已在目标处。 | `goal_pose` [x, y, yaw_rad]、`estimate` [x, y, yaw_rad]、`paper_m_planned`、`paper_m_estimated`、`sheets` | **是** |
| `failed` | 目标已开始，但无法完成。 | `reason` | **是** |
| `cancelled` | 目标被取消（§6）。 | `was`：`queued` 或 `running`；正在执行时还有 `estimate` | **是** |
| `rejected` | 这条消息没有让目标入队。 | `reason`；id 已在排队或执行时带 `duplicate: true` | **是**，重复提交除外 |
| `planned` | 仅空跑（`execute:=false`）：路径已规划，没有行驶。 | `goal_pose`、`paper_m_planned`、`sheets` | 是 |
| `cancel_unmatched` | 一次取消没有匹配到任何目标。 | `target`（没有目标字段） | — |
| `done` | `goals` 启动参数里的每个目标都已结束。通过话题发出的目标不会产生它。 | （没有目标字段） | — |

单个目标的事件顺序：

```text
accepted → started → arrived | failed | cancelled(was=running)
accepted → cancelled(was=queued)
rejected
```

**带 duplicate 的 rejected 不是该目标的结果。** 带 `"duplicate": true` 的 `rejected`
只应答那条重复消息；原来那个 id 的目标仍在进行。
`NavClient` 会忽略这些事件。

例子：

```json
{"event": "accepted", "goal": "park_east_10", "request": "park_east_10", "id": "j1", "ahead": 0}
{"event": "started", "goal": "park_east_10", "request": "park_east_10", "id": "j1"}
{"event": "arrived", "goal": "pickup", "request": "pickup", "id": "j2", "goal_pose": [0.054, -1.6, 0.0], "estimate": [0.054, -1.6, 0.0], "paper_m_planned": 0.0, "paper_m_estimated": 0, "sheets": []}
{"event": "cancelled", "goal": "park_east_10", "request": "park_east_10", "id": "j1", "was": "running", "estimate": [0.054, -1.6, 0.0]}
{"event": "rejected", "goal": "C9", "request": "C9", "id": "t3", "reason": "tile C9 is outside the 6 x 6 floor"}
{"event": "rejected", "goal": "C2", "request": "C2", "id": "j2", "duplicate": true, "reason": "id 'j2' is already queued or running"}
{"event": "cancel_unmatched", "target": "nope"}
```

`arrived` 表示定位器自己的估计已在目标的 `final_pos_tol`（2 cm）和 `final_yaw_tol`
（0.03 rad ≈ 1.7°）以内。`estimate` 是这个估计，不是地面真值。
`paper_m_*` 和 `sheets` 报告轮子在地面标签纸上滚过了多远。
它们是监控数据，不改变结果。

### 失败原因

| 事件 | `reason` 开头 | 原因 | 调度器应怎么做 |
|---|---|---|---|
| `rejected` | `cannot read goal …` | 点位名未知或语法不对。reason 里会列出合法点位。 | 改正请求，不要原样重试。 |
| `rejected` | `tile … is outside the 6 x 6 floor` | 地砖字母或行号超出范围。 | 改正请求。 |
| `rejected` | `goal message looks like JSON but does not parse`、`goal message JSON …` | JSON 格式错误。 | 改正发送端。 |
| `rejected` + `duplicate` | `id '…' is already queued or running` | 该 id 已在使用。 | 继续等原来那个目标。 |
| `failed` | `goal … puts the chassis on an obstacle` | 目标与托盘、纸箱或支架重叠。 | 换一个目标。 |
| `failed` | `no route to …`、`the goal is blocked at this heading`、`no free path at this heading` | 没有无碰撞的轴向路径，或没有转弯空间。 | 换一个朝向，或先去一个中间目标。 |
| `failed` | `drive loop gave up` | 底盘没有进展：定位丢失、底盘故障，或路上有东西。 | 先看机器人（网页视图、日志），再重试一次。 |

## 8. 执行语义

- **一次一个目标，按到达顺序。** 新目标不会抢占正在执行的目标；需要抢占时先取消。
- **路径**沿地面坐标轴走，避开地图上的托盘、纸箱和支架，并尽量让轮子不压标签纸。**没有实时避障：**
  地图上没有的东西不会被避开。
- **标签检查点：** 规划路径之前，以及在目标处做最终定位之前，底盘可能停下来等一次新的标签定位，最长 `checkpoint_wait`（3 秒）。
  定位不确定度低于 1.5 cm / 1° 时会跳过这些停顿。
- **`arrived` 之后**，导航会等 `dwell` 秒（默认 1 秒）再开始下一个目标。
- **耗时：** 0.15 m/s 时，横穿地面大约一分钟，再加上检查点和最终定位。
  每个目标 300 秒超时（`tools/seven_run.py` 用的就是这个）已经很宽裕。超时后要取消该目标，
  以免它稍后意外再动。
- **重启：** 队列存在导航进程里。进程重启（`tools/real_run.sh stop`、崩溃）时，
  排队中和正在执行的目标会丢失，并且**不会**有任何事件。用超时，或用
  `/apriltag/nav_status` 失去发布者来发现这种情况，然后重发。
- **停掉整栈**（`tools/real_run.sh stop`）会停掉导航，连带停掉任何目标。

## 9. 写调度器：清单

1. `unset ROS_DOMAIN_ID; source tools/ros_env_real.sh`，然后创建节点并订阅 `/apriltag/nav_status`。
2. 等到导航既在听又在发（`NavClient.wait_ready`），这样不会漏事件。
3. 每个目标用带唯一 `id` 的 JSON 发送。
4. 大约一秒内应收到 `accepted`（或 `rejected`）。如果都没有，检查导航是否在跑、是否是新版本
   （旧版本不认识 JSON 目标，也从不发 `accepted`）。
5. 等待带你的 id 的终态事件：`arrived`、`failed`、`cancelled` 或 `rejected`（忽略 `duplicate`）。
6. 超时后，把你的 id 发到 `/apriltag/nav_cancel`，并短暂等待 `cancelled`。
7. 只有 `arrived` 之后才把控制交给机械臂。`retarget_stack` 自己已经在听 `arrived`。

`tools/seven_run.py` 是第 1–7 步的完整例子。v3 布局这样跑：

```bash
tools/seven_run.sh --plan src/wheel_robot_stack/config/seven_v3_place_poses.yaml --layers 1-9
```

每个纸箱先去 `pickup`，再去 `seven_v3_layer<N>_place_poses.yaml` 里该槽位的 `park`。
第一层的五个点位见 §3。每次到达与 `retarget_stack` 和机械臂配合。

## 10. 源文件

| 文件 | 内容 |
|---|---|
| `src/wheel_robot_apriltag/wheel_robot_apriltag/tile_navigate.py` | 导航节点、它的参数和事件。 |
| `src/wheel_robot_apriltag/wheel_robot_apriltag/nav_queue.py` | 队列、请求解析和取消规则（单测在 `test/test_nav_queue.py`）。 |
| `src/wheel_robot_apriltag/wheel_robot_apriltag/tile_map.py` | 目标解析、点位、地砖、路径规划。 |
| `tools/nav_client.py` | 客户端库和命令行。 |
| `tools/real_run.sh` | 启动、`goto`、`cancel`、`stop`、`url`。 |
| `src/wheel_robot_stack/config/seven_v3_layer1_place_poses.yaml` | v3 第一层：槽位名、要发送的 `park`，以及机械臂示教时的停靠位姿。 |
