# ROS 2 + CycloneDDS environment for the Linkhou real robot.
#
#     source tools/ros_env_real.sh
#
# Prefer a host cyclonedds.xml (copy from config/cyclonedds.xml.example).

_ROS_ENV_REAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOCALHOST_ONLY=0

if [ -z "${CYCLONEDDS_URI:-}" ]; then
    # Prefer workspace NX profile, then ~/cyclonedds.xml, then example.
    if [ -f "$_ROS_ENV_REAL_ROOT/config/cyclonedds.xml" ]; then
        export CYCLONEDDS_URI="file://$_ROS_ENV_REAL_ROOT/config/cyclonedds.xml"
    elif [ -f "$HOME/cyclonedds.xml" ]; then
        export CYCLONEDDS_URI="file://$HOME/cyclonedds.xml"
    else
        export CYCLONEDDS_URI="file://$_ROS_ENV_REAL_ROOT/config/cyclonedds.xml.example"
    fi
fi
# EAI-PX Backend on this NX (arms / torso). Chassis stays on Cyclone domain 0.
export EAI_PX_URL="${EAI_PX_URL:-http://127.0.0.1:8800}"
export EAI_PX_OWNER="${EAI_PX_OWNER:-real_robot_pallet}"

unset FASTRTPS_DEFAULT_PROFILES_FILE

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
if [ -f "$_ROS_ENV_REAL_ROOT/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "$_ROS_ENV_REAL_ROOT/install/setup.bash"
fi
set -u

echo "real_robot_pallet env:"
echo "  ROOT=$_ROS_ENV_REAL_ROOT"
echo "  ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "  RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION"
echo "  ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY"
echo "  CYCLONEDDS_URI=$CYCLONEDDS_URI"

if ! ping -c 1 -W 1 192.168.254.100 >/dev/null 2>&1; then
    echo "WARNING: cannot ping 192.168.254.100" >&2
else
    echo "  ping 192.168.254.100: ok"
fi
