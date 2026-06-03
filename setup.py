#!/usr/bin/env python3

from setuptools import find_packages, setup
import os
from glob import glob

package_name = "edg_crx10"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="EDG",
    maintainer_email="user@example.com",
    description="EDG_CRX10: Python package for Fanuc CRX10ia motion control via MoveIt 2.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "simple_robot_control = edg_crx10.nodes.simple_robot_control:main",
            "adaptive_pose_demo = edg_crx10.nodes.adaptive_pose_demo:main",
            "trajectory_demo = edg_crx10.nodes.trajectory_demo:main",
            "cell_environment = edg_crx10.nodes.cell_environment:main",
            "capture_default_pose = edg_crx10.nodes.capture_default_pose:main",
            "check_collision = edg_crx10.nodes.check_collision:main",
            "sync_rviz_goal = edg_crx10.nodes.sync_rviz_goal:main",
        ],
    },
)
