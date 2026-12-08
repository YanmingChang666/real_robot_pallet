from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="wheel_robot_hw",
                executable="w1_joint_bridge",
                name="w1_joint_bridge",
                output="screen",
            ),
        ]
    )
