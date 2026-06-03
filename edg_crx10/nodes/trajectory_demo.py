#!/usr/bin/env python3
"""Demo: smooth joint-space motion via go_to_trajectory."""

import math

import rclpy
from rclpy.node import Node

from edg_crx10.helper import Crx10Helper


def main() -> None:
    rclpy.init()
    node = Node("trajectory_demo")
    helper = Crx10Helper(node)

    input("Press <Enter> to capture current joints and run a smooth sine trajectory")
    start = helper.get_current_joint_positions()
    if start is None:
        node.get_logger().error("Could not read /joint_states.")
        return

    period = 4.0
    steps = 200
    amplitude = math.radians(10.0)
    waypoints = []
    times = []

    for i in range(steps + 1):
        t = period * i / steps
        phase = 2.0 * math.pi * t / period
        offset = amplitude * (1.0 - math.cos(phase))
        waypoints.append([pos + offset for pos in start])
        times.append(t)

    trajectory = helper.build_joint_trajectory(helper.joint_names, waypoints, times)
    ok = helper.go_to_trajectory(trajectory, wait=True)
    node.get_logger().info(f"Trajectory finished: success={ok}")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
