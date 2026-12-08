from setuptools import setup

package_name = "wheel_robot_hw"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/w1_joint_bridge.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@todo.todo",
    description="Read-only W1 arm, waist, and lift feedback as /joint_states.",
    license="BSD",
    entry_points={
        "console_scripts": [
            "w1_joint_bridge = wheel_robot_hw.w1_joint_bridge:main",
        ],
    },
)
