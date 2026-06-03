#!/usr/bin/env python3
# Report which links/objects MoveIt thinks are in collision at the current pose.
#
# Launch the stack first, then:
#   ros2 run edg_crx10 check_collision

from __future__ import annotations

import sys

import rclpy
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from rclpy.node import Node
from sensor_msgs.msg import JointState

from edg_crx10.helper import Crx10Helper


class CheckCollisionNode(Node):
    def __init__(self) -> None:
        super().__init__("check_collision")
        self._helper = Crx10Helper(self, connect_move_group=False)
        self._client = self.create_client(GetStateValidity, "/check_state_validity")

    def run(self) -> int:
        if not self._helper.wait_for_robot_ready(timeout_sec=30.0):
            self.get_logger().error("Could not read /joint_states and TF.")
            return 1

        while rclpy.ok() and not self._client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for /check_state_validity ...")

        joints = self._helper.get_current_joint_positions()
        if joints is None:
            self.get_logger().error("Could not read joint positions.")
            return 1

        joint_state = JointState()
        joint_state.name = self._helper.joint_names
        joint_state.position = joints

        robot_state = RobotState()
        robot_state.joint_state = joint_state

        request = GetStateValidity.Request()
        request.robot_state = robot_state
        request.group_name = "manipulator"

        future = self._client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None:
            self.get_logger().error("check_state_validity call failed.")
            return 1

        if response.valid:
            self.get_logger().info("MoveIt: current state is VALID (no collision).")
            return 0

        self.get_logger().error(
            f"MoveIt: current state is INVALID ({len(response.contacts)} contact(s)):"
        )
        seen = set()
        for contact in response.contacts:
            pair = (contact.contact_body_1, contact.contact_body_2)
            if pair in seen:
                continue
            seen.add(pair)
            self.get_logger().error(
                f"  - {contact.contact_body_1}  <->  {contact.contact_body_2} "
                f"(depth {contact.depth:.4f} m)"
            )
        self.get_logger().info(
            "Tip: RViz visual meshes can look fine while MoveIt uses larger "
            "collision shapes on each link."
        )
        return 0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CheckCollisionNode()
    try:
        code = node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
