#!/usr/bin/env bash
# One-shot real-robot bringup, then later goals without restarting.
#
#   tools/real_run.sh              # steps below, then drive to pickup
#   tools/real_run.sh goto A1      # stack already up: publish one goal
#   tools/real_run.sh A1           # same as goto
#   tools/real_run.sh cancel [X]   # cancel goal X (id, text or name); no X: all goals
#   tools/real_run.sh stop         # stop the domain-0 nodes this script starts
#   tools/real_run.sh url          # print the web view address(es)
#
# Domain 0 processes always unset ROS_DOMAIN_ID before sourcing tools/ros_env_real.sh.
# Torso and arm activation are separate processes on FastRTPS domain 23 (kunpeng).
# That environment is never used to start the bridge, the localizer, or navigation.
# The W1 driver (kunpeng w1_robot, domain 23) is left running.
#
# Order:
#   0. stop leftover localize / navigate / tile_nav / tile_view / joint bridge / D435
#   1. head D435 on domain 0
#   2. activate torso and arms on domain 23; require valid waist, lift, and arm joints
#   3. joint bridge on domain 0
#   4. one AprilTag localizer (tools/tile_nav_d435.sh, navigate stays off)
#   5. web view instead of RViz (tools/tile_view_real.sh rviz:=false web:=true)
#      open http://<robot-ip>:8080/ (WEB_PORT) on any device on the network
#   6. one navigator, then the initial goal (pickup)
#
# Ctrl-C or closing the terminal stops this script only. Nodes keep running,
# and a goal already sent keeps the chassis moving. Stop them with:
#   tools/real_run.sh stop
# The hardware e-stop is what stops the wheels immediately.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/log/real_run"
MAP_DEFAULT="$ROOT/maps/wheel_robot_floor_tags_1x1.json"
W1_ROOT="/home/nvidia/kunpeng"
NAV_TIMEOUT=600
WEB_PORT="${WEB_PORT:-8080}"

say() { printf '\n== %s\n' "$*"; }
die() { printf '错误: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
用法:
  tools/real_run.sh              按顺序启动，并开到 pickup
  tools/real_run.sh goto <点位>  栈已在跑时只发目标，例如 A1、C2、C2@90
  tools/real_run.sh <点位>       同上
  tools/real_run.sh cancel [目标] 取消导航：目标是 id、点位文本或名字；不写则取消当前和排队的全部
  tools/real_run.sh stop         停掉定位、导航、网页视图、关节桥、头顶 D435（不停域 23 的 W1）
  tools/real_run.sh url          打印网页视图地址

日志: $LOG_DIR/
EOF
}

# Every process this script stops. The view's cell markers and robot_state_publisher
# are listed too: Humble's ros2 launch exits on SIGTERM without stopping its children,
# so a launch killed that way leaves them behind. realsense2_camera_node is the child
# of rs_launch.py and does not have that name on its command line.
NODE_PATTERNS=(
  apriltag_tile_localize
  apriltag_tile_navigate
  tile_nav_real.launch.py
  tile_view_real.launch.py
  apriltag_tile_web_view
  apriltag_tile_cell_viz
  tile_view_robot_state_publisher
  w1_joint_bridge
  rs_launch.py
  realsense2_camera_node
)

# Signal the jobs started by start_domain0. Each runs in its own session, so its pid is
# also its process group id. SIGINT goes to a ros2 launch alone (L), which forwards it to
# its nodes once; ros2 run (G) does not forward, so its whole group gets it. Any other
# signal goes to the whole group. A group is only signalled while it still contains the
# job's own command, so a pid file from an old run never hits a process that reused it.
signal_jobs() {
  local sig="$1" job name mode pattern pid target
  for job in localize:L:tile_nav_real.launch.py view:L:tile_view_real.launch.py \
             rviz:L:tile_view_real.launch.py navigate:G:apriltag_tile_navigate bridge:G:w1_joint_bridge \
             camera:L:rs_launch.py; do
    IFS=: read -r name mode pattern <<<"$job"
    pid="$(cat "$LOG_DIR/$name.pid" 2>/dev/null || true)"
    case "$pid" in ''|*[!0-9]*) continue ;; esac
    pgrep -g "$pid" -f "$pattern" >/dev/null 2>&1 || continue
    target="-$pid"
    if [ "$sig" = INT ] && [ "$mode" = L ]; then
      target="$pid"
    fi
    kill "-$sig" -- "$target" 2>/dev/null || true
  done
}

signal_patterns() {
  local pattern
  for pattern in "${NODE_PATTERNS[@]}"; do
    pkill "-$1" -f "$pattern" >/dev/null 2>&1 || true
  done
}

wait_gone() {
  local i
  for i in $(seq 1 $(($1 * 2))); do
    [ -z "$(leftover_nodes)" ] && return 0
    sleep 0.5
  done
  return 1
}

# A bringup that already reached its goal still waits on `ros2 topic echo` for up to
# NAV_TIMEOUT, and that process holds the lock. stop must end it too.
release_other_bringups() {
  local pid
  while read -r pid; do
    [ -n "$pid" ] || continue
    [ "$pid" = "$$" ] && continue
    [ "$pid" = "$PPID" ] && continue
    kill -TERM "$pid" 2>/dev/null || true
    pkill -TERM -P "$pid" 2>/dev/null || true
  done < <(pgrep -f '[t]ools/real_run.sh' || true)
}

stop_nodes() {
  release_other_bringups
  # SIGINT first, once per node: what Ctrl-C would do, so every node shuts down cleanly.
  signal_jobs INT
  wait_gone 5 && return 0
  # Processes from an older run, or not started by this script: by name.
  signal_patterns INT
  wait_gone 5 && return 0
  signal_jobs TERM
  signal_patterns TERM
  wait_gone 5 || true
}

leftover_nodes() {
  local pattern leftovers=""
  for pattern in "${NODE_PATTERNS[@]}"; do
    if pgrep -f "$pattern" >/dev/null 2>&1; then
      leftovers="$leftovers $pattern"
    fi
  done
  printf '%s' "$leftovers"
}

# Domain 0 command. The subshell unsets ROS_DOMAIN_ID even if this script was
# started from the domain-21 terminal.
run_domain0() {
  (
    set -euo pipefail
    cd "$ROOT"
    unset ROS_DOMAIN_ID
    # shellcheck disable=SC1091
    source "$ROOT/tools/ros_env_real.sh" >/dev/null
    if [ "${ROS_DOMAIN_ID:-}" != "0" ]; then
      echo "域 0 命令实际在 ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-unset}，已中止" >&2
      exit 1
    fi
    if [ "${RMW_IMPLEMENTATION:-}" != "rmw_cyclonedds_cpp" ]; then
      echo "域 0 命令的 RMW=${RMW_IMPLEMENTATION:-unset}，应为 rmw_cyclonedds_cpp" >&2
      exit 1
    fi
    "$@"
  )
}

start_domain0() {
  local name="$1"
  shift
  local log="$LOG_DIR/${name}.log"
  : >"$log"
  (
    # The node must not hold the bringup lock: a camera left running would
    # otherwise block every later bringup.
    exec 9>&-
    trap '' HUP
    set -euo pipefail
    cd "$ROOT"
    unset ROS_DOMAIN_ID
    # shellcheck disable=SC1091
    source "$ROOT/tools/ros_env_real.sh"
    if [ "${ROS_DOMAIN_ID:-}" != "0" ]; then
      echo "拒绝启动 ${name}: ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-unset}" >&2
      exit 1
    fi
    echo "confirmed ROS_DOMAIN_ID=${ROS_DOMAIN_ID} RMW=${RMW_IMPLEMENTATION}"
    # Own session: Ctrl-C in this terminal must not reach the nodes. This
    # subshell is not a group leader, so setsid execs in place and the pid holds.
    exec setsid -w "$@"
  ) >"$log" 2>&1 &
  local pid=$!
  echo "$pid" >"$LOG_DIR/${name}.pid"
  printf '  %s pid=%s  日志 %s\n' "$name" "$pid" "$log"
}

wait_domain0_log() {
  local name="$1"
  local log="$LOG_DIR/${name}.log"
  local pid
  pid="$(cat "$LOG_DIR/${name}.pid")"
  local i
  for i in $(seq 1 40); do
    if grep -q 'confirmed ROS_DOMAIN_ID=0 ' "$log" 2>/dev/null; then
      return 0
    fi
    if grep -q '拒绝启动' "$log" 2>/dev/null; then
      echo "---- $log ----" >&2
      cat "$log" >&2
      die "$name 没有停在域 0"
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "---- $log ----" >&2
      tail -n 60 "$log" >&2 || true
      die "$name 启动后退出了"
    fi
    sleep 0.25
  done
  echo "---- $log ----" >&2
  tail -n 40 "$log" >&2 || true
  die "$name 的日志里没有 ROS_DOMAIN_ID=0"
}

alive() {
  local name="$1"
  local pid
  pid="$(cat "$LOG_DIR/${name}.pid" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

goal_ok() {
  python3 -c 'import re,sys; g=sys.argv[1]; sys.exit(0 if g.strip() and re.fullmatch(r"[A-Za-z0-9_@.,+\- ]+", g) else 1)' "$1"
}

# ros2 topic echo --field still appends a YAML document separator.
json_payload() {
  python3 -c '
import json, sys
raw = sys.argv[1].strip()
raw = "\n".join(line for line in raw.splitlines() if line.strip() != "---").strip()
if not raw:
    sys.exit(1)
try:
    data = json.loads(raw)
except json.JSONDecodeError:
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        sys.exit(1)
    data = json.loads(raw[start:end + 1])
if isinstance(data, str):
    data = json.loads(data)
if not isinstance(data, dict):
    sys.exit(1)
sys.stdout.write(json.dumps(data))
' "$1"
}

body_flags_ok() {
  local payload
  payload="$(json_payload "$1")" || return 1
  python3 -c '
import json, sys
data = json.loads(sys.argv[1])
tilt_axis = data.get("tilt") if isinstance(data.get("tilt"), dict) else {}
yaw_axis = data.get("yaw") if isinstance(data.get("yaw"), dict) else {}
waist = data.get("waist") if isinstance(data.get("waist"), dict) else {}
lift = data.get("lift") if isinstance(data.get("lift"), dict) else {}
tilt = tilt_axis.get("feedback_valid", waist.get("tilt_valid"))
yaw = yaw_axis.get("feedback_valid", waist.get("yaw_valid"))
lift_ok = lift.get("feedback_valid")
print(f"tilt_valid={tilt} yaw_valid={yaw} lift.feedback_valid={lift_ok}")
sys.exit(0 if tilt is True and yaw is True and lift_ok is True else 1)
' "$payload"
}

arm_feedback_ok() {
  local payload
  payload="$(json_payload "$1")" || return 1
  python3 -c '
import json, sys
data = json.loads(sys.argv[1])

def ready(arm):
    if not isinstance(arm, dict) or arm.get("feedback_valid") is not True:
        return False
    joint = arm.get("joint")
    degrees = joint.get("joints_deg") if isinstance(joint, dict) else None
    return isinstance(degrees, list) and len(degrees) >= 7

left = ready(data.get("left_arm"))
right = ready(data.get("right_arm"))
print(f"left_arm={left} right_arm={right}")
sys.exit(0 if left and right else 1)
' "$payload"
}

joint_names_ok() {
  python3 -c '
import re, sys
names = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", sys.stdin.read()))
need = ["linear_Link", "waist_pitch_Link", "waist_yaw_Link"]
need += [f"Link{i}_L_joint" for i in range(1, 8)]
need += [f"Link{i}_R_joint" for i in range(1, 8)]
missing = [item for item in need if item not in names]
if missing:
    print("缺少: " + ", ".join(missing))
    sys.exit(1)
print("关节名齐全: linear_Link, waist_pitch_Link, waist_yaw_Link, Link1..7 左右臂")
' 
}

status_has_tags() {
  local payload
  payload="$(json_payload "$1")" || return 1
  python3 -c '
import json, sys
data = json.loads(sys.argv[1])
seen = data.get("seen") or []
print("seen=" + ",".join(str(item) for item in seen))
sys.exit(0 if seen else 1)
' "$payload"
}

service_succeeded() {
  python3 -c '
import sys
text = sys.stdin.read()
ok = ("success=True" in text) or ("success: true" in text) or ("success: True" in text)
sys.exit(0 if ok else 1)
'
}

nav_matches() {
  # stdin: nav_status JSON lines. argv: goal, result file.
  python3 -c '
import json, sys
goal, path = sys.argv[1], sys.argv[2]
want = goal.strip().casefold()
for line in sys.stdin:
    line = line.strip()
    if not line or line == "---":
        continue
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        print(line, flush=True)
        continue
    print(json.dumps(data, ensure_ascii=False), flush=True)
    event = data.get("event")
    if event not in ("arrived", "failed", "cancelled", "rejected"):
        continue
    # The navigator echoes the text it was sent as "request"; its "goal" is
    # normalised (C2@090 -> C2@90, 1,2@90 -> 1,2). Builds without "request"
    # are matched on the name.
    request = data.get("request")
    name = request if isinstance(request, str) else data.get("goal")
    if not isinstance(name, str) or name.strip().casefold() != want:
        continue
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(event + "\n")
    sys.exit(0 if event == "arrived" else 2)
sys.exit(1)
' "$1" "$2"
}

web_urls() {
  local ip
  for ip in $(hostname -I 2>/dev/null); do
    case "$ip" in *:*) continue ;; esac   # IPv6: skip
    echo "  http://$ip:$WEB_PORT/"
  done
}

wait_web() {
  local i
  for i in $(seq 1 30); do
    if python3 -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2).read(1)' \
        "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
      return 0
    fi
    alive view || return 1
    sleep 0.5
  done
  return 1
}

resolve_map() {
  # shellcheck disable=SC1091
  source "$ROOT/tools/tag_map.sh"
  if [ ! -f "$MAP" ]; then
    die "地图不存在: $MAP"
  fi
  RESOLVED_MAP="$MAP"
}

# ros2 run's own command line also contains the node name. Count the executable
# path (.../lib/<pkg>/<node>) so one navigator is not reported as two.
count_matching() {
  local pattern="$1"
  local lines
  lines="$(pgrep -af "$pattern" 2>/dev/null || true)"
  if [ -z "$lines" ]; then
    echo 0
    return
  fi
  printf '%s\n' "$lines" | grep -v -e 'pgrep' -e 'real_run.sh' -e 'ros2 run ' | wc -l | tr -d '[:space:]'
  printf '\n'
}

# The domain line is logged before exec, so the launch/node command may not
# be visible for a moment after wait_domain0_log returns.
wait_one() {
  local pattern="$1"
  local label="$2"
  local i count
  for i in $(seq 1 20); do
    count="$(count_matching "$pattern")"
    if [ "$count" -eq 1 ]; then
      return 0
    fi
    if [ "$count" -gt 1 ]; then
      pgrep -af "$pattern" >&2 || true
      die "$label 有 $count 个，只要一个"
    fi
    sleep 0.25
  done
  pgrep -af "$pattern" >&2 || true
  die "$label 没有起来"
}

# Kunpeng W1: FastRTPS domain 23. Do not reuse the domain-0 ros2cli daemon.
source_w1() {
  (
    set +u
    cd "$W1_ROOT"
    # shellcheck disable=SC1091
    source ./runtime_env.sh
    # shellcheck disable=SC1091
    source "$RELEASE/ros/install/local_setup.bash"
    unset CYCLONEDDS_URI
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export ROS_DOMAIN_ID=23
    export ROS_DISABLE_DAEMON=1
    set -u
    if [ "${ROS_DOMAIN_ID:-}" != "23" ] || [ -n "${CYCLONEDDS_URI:-}" ]; then
      echo "W1 环境不对: ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-unset} CYCLONEDDS_URI=${CYCLONEDDS_URI:-}" >&2
      exit 1
    fi
    if [ "${RMW_IMPLEMENTATION:-}" != "rmw_fastrtps_cpp" ]; then
      echo "W1 环境 RMW=${RMW_IMPLEMENTATION:-unset}，应为 rmw_fastrtps_cpp" >&2
      exit 1
    fi
    "$@"
  )
}

activate_torso() {
  source_w1 timeout 40 ros2 service call /W1/waist/activate std_srvs/srv/SetBool '{data: true}'
}

# The arm driver publishes /W1/arm/state while disconnected, with feedback_valid
# false and joint null. Unlike the waist, it does not connect by itself.
activate_arms() {
  source_w1 timeout 60 ros2 service call /W1/arm/activate std_srvs/srv/SetBool '{data: true}'
}

# One subscription for the whole wait. ros2 topic hz exits on a 4s timeout and
# often prints nothing while the D435 is reconnecting every minute.
color_rate() {
  local seconds="$1"
  run_domain0 python3 -c '
import sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
seconds = float(sys.argv[1])
rclpy.init()
node = rclpy.create_node("real_run_color_rate")
state = {"n": 0, "t0": None}

def cb(msg):
    state["n"] += 1
    if state["t0"] is None:
        state["t0"] = time.monotonic()

node.create_subscription(Image, "/camera/camera/color/image_raw", cb, qos_profile_sensor_data)
deadline = time.monotonic() + seconds
while time.monotonic() < deadline and state["n"] < 10:
    rclpy.spin_once(node, timeout_sec=0.2)
n = state["n"]
ok = n >= 2 and state["t0"] is not None
if ok:
    dt = max(time.monotonic() - state["t0"], 1e-3)
    print("average rate: %.3f" % ((n - 1) / dt), flush=True)
node.destroy_node()
rclpy.shutdown()
sys.exit(0 if ok else 1)
' "$seconds"
}

wait_camera() {
  color_rate 70
}

wait_joints() {
  local output="" deadline=$((SECONDS + 25))
  while [ "$SECONDS" -lt "$deadline" ]; do
    output="$(run_domain0 timeout 4 ros2 topic echo /joint_states --once --field name 2>/dev/null || true)"
    if printf '%s\n' "$output" | joint_names_ok >/dev/null; then
      printf '%s\n' "$output" | joint_names_ok
      return 0
    fi
    sleep 1
  done
  printf '%s\n' "$output" | joint_names_ok || true
  return 1
}

wait_fix() {
  local output="" tf="" skips_at_fix=0 skips_after=0
  local log="$LOG_DIR/localize.log"
  local deadline=$((SECONDS + 90))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if grep -q 'another localizer' "$log" 2>/dev/null; then
      die "定位日志出现 another localizer。先 tools/real_run.sh stop，确认没有第二个定位。"
    fi
    output="$(run_domain0 timeout 5 ros2 topic echo /apriltag/status --once --field data 2>/dev/null || true)"
    if status_has_tags "$output" >"$LOG_DIR/seen.txt" 2>/dev/null; then
      cat "$LOG_DIR/seen.txt"
      skips_at_fix="$(grep -c 'skipping D435 images' "$log" 2>/dev/null || true)"
      skips_at_fix="${skips_at_fix:-0}"
      tf="$(run_domain0 timeout 8 ros2 run tf2_ros tf2_echo world base_link 2>&1 || true)"
      if printf '%s\n' "$tf" | grep -q 'Translation'; then
        printf '%s\n' "$tf" | awk 'BEGIN{p=0} /Translation/{p=1} p{print} p&&/Rotation/{c++; if(c==2) exit}'
        sleep 6
        if grep -q 'another localizer' "$log"; then
          die "定位日志出现 another localizer。"
        fi
        skips_after="$(grep -c 'skipping D435 images' "$log" 2>/dev/null || true)"
        skips_after="${skips_after:-0}"
        if [ "$skips_after" -gt "$skips_at_fix" ]; then
          die "已经有位姿之后仍在 skipping D435 images。看 $log"
        fi
        if [ "$skips_at_fix" -gt 0 ]; then
          echo "启动瞬间有过 skipping D435 images，之后没有再出现。"
        fi
        return 0
      fi
      echo "看到码了，world -> base_link 还没有，继续等。"
    elif [ $((SECONDS % 10)) -lt 2 ]; then
      echo "还没有 AprilTag。把头顶相机对准地板码。"
    fi
    sleep 2
  done
  return 1
}

wait_navigator_ready() {
  local i
  local log="$LOG_DIR/navigate.log"
  for i in $(seq 1 40); do
    if grep -q 'Localized at' "$log" 2>/dev/null; then
      grep 'Localized at' "$log" | tail -1
      return 0
    fi
    if ! alive navigate; then
      echo "---- $log ----" >&2
      tail -n 80 "$log" >&2 || true
      die "导航进程退出了"
    fi
    sleep 1
  done
  echo "---- $log ----" >&2
  tail -n 40 "$log" >&2 || true
  die "导航 40 秒内没有定位到位姿"
}

publish_goal() {
  local goal="$1"
  say "发送目标 $goal"
  run_domain0 ros2 topic pub --once /apriltag/goto_name std_msgs/msg/String "{data: '$goal'}"
}

watch_goal() {
  local goal="$1"
  local result="$LOG_DIR/nav_result"
  local fifo="$LOG_DIR/nav_status.fifo"
  local echo_pid status
  rm -f "$result" "$fifo"
  mkfifo "$fifo"
  (
    set -euo pipefail
    cd "$ROOT"
    unset ROS_DOMAIN_ID
    # shellcheck disable=SC1091
    source "$ROOT/tools/ros_env_real.sh" >/dev/null
    [ "${ROS_DOMAIN_ID:-}" = "0" ]
    exec timeout "$NAV_TIMEOUT" ros2 topic echo /apriltag/nav_status --field data
  ) >"$fifo" &
  echo_pid=$!
  set +e
  nav_matches "$goal" "$result" <"$fifo"
  status=$?
  set -e
  # topic echo otherwise stays up until NAV_TIMEOUT and keeps the bringup lock.
  kill "$echo_pid" 2>/dev/null || true
  wait "$echo_pid" 2>/dev/null || true
  rm -f "$fifo"
  return "$status"
}

send_goal() {
  local goal="$1"
  goal_ok "$goal" || die "点位只能包含字母、数字、_ @ . , + - 和空格: $goal"
  local nav_count
  nav_count="$(count_matching '/apriltag_tile_navigate')"
  if [ "$nav_count" -eq 0 ]; then
    die "导航没在跑。先执行 tools/real_run.sh ，到点之后再发 $goal"
  fi
  if [ "$nav_count" -gt 1 ]; then
    die "有 $nav_count 个 apriltag_tile_navigate。先 tools/real_run.sh stop"
  fi
  local launch_count
  launch_count="$(count_matching 'tile_nav_real.launch.py')"
  if [ "$launch_count" -gt 1 ]; then
    die "有 $launch_count 个 tile_nav_real，不能导航"
  fi
  if pgrep -af 'cmd_vel_motor|teleop_twist_keyboard' >/dev/null 2>&1; then
    die "cmd_vel_motor 或键盘遥控还在。先停掉，否则会和导航抢方向盘"
  fi

  watch_goal "$goal" &
  local watcher=$!
  sleep 2
  if ! publish_goal "$goal"; then
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    die "目标 $goal 没有发出去"
  fi
  local status=0
  wait "$watcher"
  status=$?
  if [ -f "$LOG_DIR/nav_result" ] && [ "$(cat "$LOG_DIR/nav_result")" = "arrived" ]; then
    echo "已到达 $goal。下一个点: tools/real_run.sh goto <点位>"
    return 0
  fi
  local result=""
  [ -f "$LOG_DIR/nav_result" ] && result="$(cat "$LOG_DIR/nav_result")"
  case "$result" in
    failed) die "目标 $goal 失败。导航还在，看 $LOG_DIR/navigate.log 后可以再发一次" ;;
    cancelled) die "目标 $goal 被取消。导航还在。" ;;
    rejected) die "导航没有接受目标 $goal（点位写错？）。看 $LOG_DIR/navigate.log" ;;
  esac
  die "等了 ${NAV_TIMEOUT} 秒还没有 $goal 的 arrived/failed（watch=$status）。导航还在。"
}

bringup() {
  mkdir -p "$LOG_DIR"
  exec 9>"$LOG_DIR/bringup.lock"
  if ! flock -n 9; then
    die "另一个 tools/real_run.sh 正在启动"
  fi
  if [ ! -f "$ROOT/install/setup.bash" ]; then
    die "没有 $ROOT/install/setup.bash ，先在这个工作空间 colcon build"
  fi
  if [ ! -f "$W1_ROOT/runtime_env.sh" ] || [ ! -f "$W1_ROOT/release/ros/install/local_setup.bash" ]; then
    die "没有 $W1_ROOT 的 runtime_env.sh 或 release/ros/install/local_setup.bash"
  fi

  # Drop a domain inherited from the caller's shell. Children set their own.
  unset ROS_DOMAIN_ID

  say "0. 停掉旧的定位、导航、网页视图、关节桥、头顶 D435"
  stop_nodes
  local left
  left="$(leftover_nodes)"
  if [ -n "$left" ]; then
    die "这些进程还在:$left"
  fi
  echo "域 23 上的 W1 驱动保持不动。旧的 rs_launch.py 已停，接下来重新打开头顶 D435。"

  say "1. 头顶 D435（域 0）"
  local color_line=""
  if color_line="$(color_rate 8)"; then
    echo "彩色图已经在发，不重复启动 rs_launch.py。"
    echo "$color_line"
  else
    if pgrep -f 'rs_launch.py' >/dev/null 2>&1; then
      die "rs_launch.py 还在，但域 0 看不到 /camera/camera/color/image_raw。执行 tools/real_run.sh stop 后再启动。"
    fi
    echo "等 D435 从刚才的 USB 断开里恢复。"
    sleep 2
    start_domain0 camera \
      ros2 launch realsense2_camera rs_launch.py \
      rgb_camera.color_profile:=1280,720,30 \
      depth_module.depth_profile:=1280,720,15 \
      align_depth.enable:=true \
      enable_color:=true \
      enable_depth:=true
    wait_domain0_log camera
    if ! wait_camera; then
      echo "---- $LOG_DIR/camera.log ----" >&2
      tail -n 40 "$LOG_DIR/camera.log" >&2 || true
      die "约 70 秒内没有连续的 /camera/camera/color/image_raw。D435 大约每 60 秒从 USB 掉线一次。"
    fi
  fi

  say "2. 激活躯干（单独的域 23 进程，用完即退）"
  local service_out
  service_out="$(activate_torso 2>&1)" || {
    printf '%s\n' "$service_out" >&2
    die "激活躯干失败。这个失败不会把域 23 留在当前脚本里。"
  }
  printf '%s\n' "$service_out"
  if ! printf '%s\n' "$service_out" | service_succeeded; then
    die "/W1/waist/activate 没有 success=True"
  fi
  local state_out="" flags=1 i
  for i in $(seq 1 15); do
    state_out="$(source_w1 timeout 8 ros2 topic echo /W1/waist/state --once --field data)" || state_out=""
    if [ -n "$state_out" ] && flags_text="$(body_flags_ok "$state_out")"; then
      echo "$flags_text"
      flags=0
      break
    fi
    sleep 1
  done
  if [ "$flags" -ne 0 ]; then
    echo "最后一帧状态:" >&2
    printf '%s\n' "$state_out" >&2
    die "tilt_valid、yaw_valid、lift.feedback_valid 没有都是 true"
  fi

  say "2b. 连接双臂（单独的域 23 进程，用完即退）"
  local arm_out
  arm_out="$(activate_arms 2>&1)" || {
    printf '%s\n' "$arm_out" >&2
    die "连接双臂失败。这个失败不会把域 23 留在当前脚本里。"
  }
  printf '%s\n' "$arm_out"
  if ! printf '%s\n' "$arm_out" | service_succeeded; then
    die "/W1/arm/activate 没有 success=True"
  fi
  local arm_state="" arm_flags=1
  for i in $(seq 1 15); do
    arm_state="$(source_w1 timeout 8 ros2 topic echo /W1/arm/state --once --field data)" || arm_state=""
    if [ -n "$arm_state" ] && arm_text="$(arm_feedback_ok "$arm_state")"; then
      echo "$arm_text"
      arm_flags=0
      break
    fi
    sleep 1
  done
  if [ "$arm_flags" -ne 0 ]; then
    echo "最后一帧手臂状态:" >&2
    printf '%s\n' "$arm_state" >&2
    die "左右臂 feedback_valid 不是 true，或 joints_deg 不足 7 个"
  fi

  say "3. 关节桥（新进程，域 0）"
  start_domain0 bridge "$ROOT/tools/w1_joint_bridge.sh"
  wait_domain0_log bridge
  if ! grep -q 'ROS_DOMAIN_ID=0' "$LOG_DIR/bridge.log"; then
    die "关节桥日志里不是 ROS_DOMAIN_ID=0"
  fi
  if ! wait_joints; then
    echo "---- $LOG_DIR/bridge.log ----" >&2
    tail -n 40 "$LOG_DIR/bridge.log" >&2 || true
    die "/joint_states 里没有躯干和左右臂关节名"
  fi

  say "4. 定位（只开一个 tile_nav，导航先不开）"
  echo "确认头顶相机对准地板 AprilTag。"
  resolve_map
  start_domain0 localize "$ROOT/tools/tile_nav_d435.sh"
  wait_domain0_log localize
  wait_one 'tile_nav_real.launch.py' 'tile_nav_real'
  if ! wait_fix; then
    echo "---- $LOG_DIR/localize.log ----" >&2
    tail -n 50 "$LOG_DIR/localize.log" >&2 || true
    die "没有同时拿到 AprilTag 和 world -> base_link。对准地板码后可 tools/real_run.sh stop 再来。"
  fi

  say "5. 网页视图（不开 RViz）"
  # Same markers and TF as RViz (tile_view_real.launch.py), served as a web page.
  start_domain0 view "$ROOT/tools/tile_view_real.sh" \
    rviz:=false web:=true "web_port:=$WEB_PORT" web_front_image:=none
  wait_domain0_log view
  if wait_web; then
    echo "网页视图已开，在同一网络的手机/电脑浏览器打开:"
    web_urls
  else
    echo "---- $LOG_DIR/view.log ----" >&2
    tail -n 40 "$LOG_DIR/view.log" >&2 || true
    echo "网页视图没起来（端口 $WEB_PORT 被占用？）。导航仍会继续。"
  fi

  say "6. 导航到 pickup（不再开第二个 tile_nav）"
  wait_one 'tile_nav_real.launch.py' 'tile_nav_real'
  if pgrep -af 'cmd_vel_motor|teleop_twist_keyboard' >/dev/null 2>&1; then
    die "cmd_vel_motor 或键盘遥控还在，拒绝导航"
  fi
  # NAV_PARAMS: extra navigator parameters, e.g.
  #   NAV_PARAMS="manual_max_linear:=0.25 dwell:=4.0" tools/real_run.sh
  # (cruise speed follows manual_max_linear; it is read once at start).
  local nav_args=(
    ros2 run wheel_robot_apriltag apriltag_tile_navigate --ros-args
    -p "map_path:=$RESOLVED_MAP"
    -p execute:=true
    -p manual_move:=true
    -p serve:=true
  )
  if [ -n "${NAV_PARAMS:-}" ]; then
    local token
    for token in $NAV_PARAMS; do
      nav_args+=(-p "$token")
    done
    echo "导航额外参数: $NAV_PARAMS"
  fi
  start_domain0 navigate "${nav_args[@]}"
  wait_domain0_log navigate
  wait_one '/apriltag_tile_navigate' 'apriltag_tile_navigate'
  wait_navigator_ready
  echo "底盘将开到 pickup（世界坐标约 (0.054, -1.6)，朝向 0）。急停用车上急停。"
  send_goal pickup
  echo "栈留着。之后只发点位: tools/real_run.sh goto A1"
  echo "日志目录: $LOG_DIR"
}

main() {
  local cmd="${1:-up}"
  case "$cmd" in
    -h|--help|help) usage ;;
    url) web_urls ;;
    cancel)
      [ "$#" -le 2 ] || die "用法: tools/real_run.sh cancel [目标]"
      local target="${2:-all}"
      python3 -c 'import re,sys; sys.exit(0 if re.fullmatch(r"[A-Za-z0-9_@.,+\-* ]+", sys.argv[1]) else 1)' "$target" \
        || die "取消目标只能包含字母、数字、_ @ . , + - * 和空格: $target"
      mkdir -p "$LOG_DIR"
      unset ROS_DOMAIN_ID
      say "取消导航目标: $target"
      run_domain0 ros2 topic pub --once /apriltag/nav_cancel std_msgs/msg/String "{data: '$target'}"
      ;;
    stop)
      say "停止域 0 的定位、导航、网页视图、关节桥、头顶 D435"
      stop_nodes
      local left
      left="$(leftover_nodes)"
      if [ -n "$left" ]; then
        die "还在:$left"
      fi
      echo "已停。域 23 的 W1 驱动没动。"
      ;;
    up)
      [ "$#" -eq 0 ] || [ "$#" -eq 1 ] || die "启动不要带参数。到了 pickup 之后用 tools/real_run.sh goto <点位>"
      bringup
      ;;
    goto)
      [ "$#" -eq 2 ] || die "用法: tools/real_run.sh goto <点位>"
      mkdir -p "$LOG_DIR"
      unset ROS_DOMAIN_ID
      send_goal "$2"
      ;;
    *)
      [ "$#" -eq 1 ] || die "用法见 tools/real_run.sh help"
      mkdir -p "$LOG_DIR"
      unset ROS_DOMAIN_ID
      send_goal "$1"
      ;;
  esac
}

main "$@"
