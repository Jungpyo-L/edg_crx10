#!/usr/bin/env python3
# Basic Fanuc CRX10ia demo — all poses in TCP (tool tip) coordinates.
#
# Tool offset: config/tool_offset.yaml (flange -> TCP).
# Home joints: config/initial_joint_positions.yaml
#
#   Enter -> default home (joints)
#   Enter -> pose A (+X from home TCP, same orientation)
#   Enter -> pose B (+Y from home TCP, same orientation)
#   Enter -> rotate +30 deg about TCP Y (pivot at tool tip)
#
# If the robot is red in RViz at launch, home joints collide with the table.
# Fix initial_joint_positions.yaml, relaunch, then re-run capture_default_pose.

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

from edg_crx10.helper import Crx10Helper


def main() -> None:
    rclpy.init()
    node = Node("edg_experiment")
    helper = Crx10Helper(node, pose_frame="tcp")
    helper.sleep(0.5)

    # Override config/tool_offset.yaml here for quick tests (flange -> TCP in flange frame).
    tool_offset_pos = [0.0, 0.0, 0.0]
    tool_offset_orientation = [0.0, 0.0, 0.0, 1.0]
    helper.set_tool_offset(tool_offset_pos, tool_offset_orientation)

    default_pose = helper.load_default_pose()
    # default_pose = [0.54, -0.15, 0.625]
    default_pos = [
        default_pose.pose.position.x,
        default_pose.pose.position.y,
        default_pose.pose.position.z,
    ]
    default_orientation = helper.orientation_from_pose(default_pose)
    # default_orientation = [0.0, 0.7071080798594738, 0.0, 0.7071054825112362]
    # default_euler_xyz_rad = [pi, pi/2, pi]

    position_a = [default_pos[0] + 0.1, default_pos[1], default_pos[2]]
    position_b = [default_pos[0], default_pos[1] + 0.1, default_pos[2]]

    node.get_logger().info(f"TCP home xyz: {default_pos}")
    node.get_logger().info(f"Pose A (+0.1 m X): {position_a}")
    node.get_logger().info(f"Pose B (+0.1 m Y): {position_b}")
    if helper.has_tool_offset:
        node.get_logger().info("Tool offset active — all poses are TCP in base_link")
    else:
        node.get_logger().info("No tool offset — TCP equals flange")

    try:
        input("Press <Enter> to go to default home (joints)")
        if not helper.go_to_default_joints():
            node.get_logger().warn("Joint move to home failed (see controller logs).")
        helper.sleep(1.0)
        current = helper.get_current_pose()
        if current is not None:
            print("TCP at home:", helper.pose_to_list(current))

        input("Press <Enter> to go to pose A (+X)")
        if not helper.go_to_position(position_a, default_orientation):
            node.get_logger().error(
                "Move to A failed. If START_STATE_IN_COLLISION, fix home joints "
                "in initial_joint_positions.yaml and re-capture default_flange_pose.yaml."
            )
        helper.sleep(1.0)
        current = helper.get_current_pose()
        if current is not None:
            print("TCP at A:", helper.pose_to_list(current))

        input("Press <Enter> to go to pose B (+0.1 m Y from home)")
        helper.go_to_position(position_b, default_orientation)
        helper.sleep(1.0)
        current = helper.get_current_pose()
        if current is not None:
            print("TCP at B:", helper.pose_to_list(current))

        input("Press <Enter> to rotate +30 deg about TCP Y (at pose B)")
        pose_b = helper.get_pose_obj(position_b, default_orientation)
        pose_b_rotated = helper.rotate_pose_about_tcp_axis(pose_b, "Y", 30)
        helper.go_to_pose(pose_b_rotated)
        helper.sleep(1.0)
        current = helper.get_current_pose()
        if current is not None:
            print("TCP after rotate:", helper.pose_to_list(current))
            roll, pitch, yaw = helper.euler_from_quaternion(
                helper.orientation_from_pose(current)
            )
            print(
                "rpy_deg:",
                [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)],
            )

        print("============ Python CRX10 simple_robot_control complete!")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
