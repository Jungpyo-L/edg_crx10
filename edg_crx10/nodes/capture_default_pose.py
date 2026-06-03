#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Capture the current flange pose and joint state into default_flange_pose.yaml.
#
# Launch the stack first (robot at home / default joints in RViz), then:
#   ros2 run edg_crx10 capture_default_pose --output src/edg_crx10/config/default_flange_pose.yaml
#   colcon build --packages-select edg_crx10

from __future__ import annotations

import argparse
import math
import sys

import rclpy
import yaml
from rclpy.node import Node

from edg_crx10.helper import Crx10Helper
from edg_crx10.helper.default_pose import (
    package_config_path,
    pose_and_joints_to_config,
    write_default_flange_pose_config,
)


def main(args=None) -> None:
    parser = argparse.ArgumentParser(
        description="Capture flange pose + joints for config/default_flange_pose.yaml"
    )
    parser.add_argument(
        "--output",
        default="",
        help="Write YAML to this path (default: print to stdout only)",
    )
    parser.add_argument(
        "--wait-sec",
        type=float,
        default=30.0,
        help="Seconds to wait for TF and /joint_states (default: 30)",
    )
    parsed = parser.parse_args(args=args)

    rclpy.init(args=args)
    node = Node("capture_default_pose")
    helper = Crx10Helper(node, connect_move_group=False)

    if not helper.wait_for_robot_ready(timeout_sec=parsed.wait_sec):
        node.get_logger().error(
            "Robot state not available. Launch the full stack first, then retry:\n"
            "  ros2 launch edg_crx10 crx_control.launch.py use_mock:=true"
        )
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    pose = helper.get_current_flange_pose()
    joints = helper.get_current_joint_positions()
    if pose is None:
        node.get_logger().error("TF lookup failed for flange pose in base_link.")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)
    if joints is None:
        node.get_logger().error("Could not read /joint_states.")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    config = pose_and_joints_to_config(pose, joints, helper.joint_names)
    roll, pitch, yaw = helper.euler_from_quaternion(config["orientation"])
    config["euler_xyz_rad"] = [roll, pitch, yaw]
    config["euler_xyz_deg"] = [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
    node.get_logger().info(
        "Captured default pose: "
        f"xyz={config['position']} "
        f"quat={config['orientation']} "
        f"rpy_deg={config['euler_xyz_deg']} "
        f"joints={config['joints']}"
    )

    if parsed.output:
        write_default_flange_pose_config(parsed.output, config)
        node.get_logger().info(f"Wrote {parsed.output}")
    else:
        print(yaml.safe_dump(config, sort_keys=False, default_flow_style=False))

    default_path = package_config_path("default_flange_pose.yaml")
    node.get_logger().info(
        f"Installed config path (after rebuild): {default_path}"
    )

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
