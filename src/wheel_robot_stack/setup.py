from setuptools import setup

package_name = "wheel_robot_stack"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/wheel_robot_arm.urdf", "config/left_arm_states.yaml", "config/left_arm_states_demo_slot0.yaml", "config/layer1_place_poses.yaml", "config/ring8_place_poses.yaml", "config/seven_place_poses.yaml", "config/seven_layer1_place_poses.yaml", "config/seven_layer2_place_poses.yaml", "config/seven_layer3_place_poses.yaml", "config/seven_v2_place_poses.yaml", "config/seven_v2_layer1_place_poses.yaml", "config/seven_v2_layer2_place_poses.yaml", "config/seven_v2_layer3_place_poses.yaml", "config/seven_v3_place_poses.yaml", "config/seven_v3_layer1_place_poses.yaml", "config/seven_v3_layer2_place_poses.yaml", "config/seven_v3_layer3_place_poses.yaml", "config/seven_v3_layer4_place_poses.yaml", "config/seven_v3_layer5_place_poses.yaml", "config/seven_v3_layer6_place_poses.yaml", "config/seven_v3_layer7_place_poses.yaml", "config/seven_v3_layer8_place_poses.yaml", "config/pose_check.rviz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@todo.todo",
    description="Pallet pattern and suction pick-and-place for the wheel robot in Isaac Sim.",
    license="BSD",
    entry_points={
        "console_scripts": [
            "stack_boxes = wheel_robot_stack.stack_boxes:main",
            "stack_eleven = wheel_robot_stack.stack_eleven:main",
            "arm_remap = wheel_robot_stack.arm_remap:main",
            "arm_base = wheel_robot_stack.arm_base:main",
            "pose_check = wheel_robot_stack.pose_check:main",
            "retarget_stack = wheel_robot_stack.retarget_stack:main",
        ],
    },
)
