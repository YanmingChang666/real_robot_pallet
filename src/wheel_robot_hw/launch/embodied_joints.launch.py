from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="wheel_robot_hw",
                executable="embodied_joint_state",
                name="embodied_joint_state",
                output="screen",
            ),
        ]
    )
