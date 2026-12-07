from setuptools import setup

package_name = "wheel_robot_hw"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/launch",
            ["launch/eai_px_bridge.launch.py", "launch/embodied_joints.launch.py"],
        ),
        ("share/" + package_name + "/config", ["config/eai_px_bridge.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@todo.todo",
    description="EAI-PX HTTP bridge for real dual-arm / torso control on NX.",
    license="BSD",
    entry_points={
        "console_scripts": [
            "eai_px_bridge = wheel_robot_hw.eai_px_bridge:main",
            "embodied_joint_state = wheel_robot_hw.embodied_joint_state:main",
        ],
    },
)
