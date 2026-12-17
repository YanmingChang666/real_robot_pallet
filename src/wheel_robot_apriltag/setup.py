from setuptools import setup

package_name = "wheel_robot_apriltag"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/launch",
            [
                "launch/tile_nav_real.launch.py",
                "launch/tile_view.launch.py",
                "launch/tile_view_real.launch.py",
                "launch/calib_view.launch.py",
            ],
        ),
        ("share/" + package_name + "/web", ["web/tile_view.html"]),
        (
            "share/" + package_name + "/config",
            ["config/tile_view.rviz", "config/tile_view_real.rviz", "config/calib_watch.rviz", "config/calib_targets.json", "config/torso_chain.urdf", "config/localize_d435.rviz", "config/stop_tags.example.json"],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@todo.todo",
    description="Real-robot AprilTag tile localization and chassis navigation for palletizing.",
    license="BSD",
    entry_points={
        "console_scripts": [
            "apriltag_localize = wheel_robot_apriltag.localize:main",
            "apriltag_navigate = wheel_robot_apriltag.navigate:main",
            "apriltag_supervise = wheel_robot_apriltag.supervise:main",
            "apriltag_staged = wheel_robot_apriltag.staged:main",
            "apriltag_printed_localize = wheel_robot_apriltag.printed_localize:main",
            "apriltag_tile_localize = wheel_robot_apriltag.tile_localize:main",
            "apriltag_tile_navigate = wheel_robot_apriltag.tile_navigate:main",
            "apriltag_tile_cell_viz = wheel_robot_apriltag.tile_cell_viz:main",
            "apriltag_tile_web_view = wheel_robot_apriltag.tile_web_view:main",
            "apriltag_d435_calib = wheel_robot_apriltag.d435_calib_node:main",
            "apriltag_stop_localize = wheel_robot_apriltag.stop_localize:main",
        ],
    },
)
