#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Sync MoveIt RViz goal ghost to the current robot pose after launch.
#
# Requires MotionPlanning -> "Allow External Comm." enabled (see rviz/crx_control.rviz).
# Publishes to /rviz/moveit/update_goal_state (std_msgs/Empty).

from __future__ import annotations

import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty


class SyncRvizGoalNode(Node):
    def __init__(self) -> None:
        super().__init__("sync_rviz_goal")

        self._topic = self.declare_parameter(
            "update_goal_topic", "/rviz/moveit/update_goal_state"
        ).value
        self._wait_for_joint_states_sec = float(
            self.declare_parameter("wait_for_joint_states_sec", 10.0).value
        )
        self._rviz_settle_sec = float(
            self.declare_parameter("rviz_settle_sec", 4.0).value
        )
        self._publish_attempts = int(
            self.declare_parameter("publish_attempts", 5).value
        )
        self._publish_period_sec = float(
            self.declare_parameter("publish_period_sec", 1.0).value
        )

        self._got_joint_states = False
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self._publisher = self.create_publisher(Empty, self._topic, 10)

        self.get_logger().info(
            "Waiting for /joint_states, then syncing RViz goal ghost via "
            f"{self._topic}"
        )
        self._run_sync()

    def _on_joint_states(self, _msg: JointState) -> None:
        self._got_joint_states = True

    def _run_sync(self) -> None:
        deadline = time.monotonic() + self._wait_for_joint_states_sec
        while rclpy.ok() and not self._got_joint_states and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)

        if not self._got_joint_states:
            self.get_logger().warn(
                "No /joint_states received yet; syncing goal state anyway."
            )

        time.sleep(self._rviz_settle_sec)

        msg = Empty()
        for attempt in range(1, self._publish_attempts + 1):
            if not rclpy.ok():
                return
            self._publisher.publish(msg)
            self.get_logger().info(
                f"Published RViz goal sync ({attempt}/{self._publish_attempts})"
            )
            if attempt < self._publish_attempts:
                time.sleep(self._publish_period_sec)

        self.get_logger().info("RViz goal ghost should match the current robot pose.")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SyncRvizGoalNode()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main(sys.argv)
