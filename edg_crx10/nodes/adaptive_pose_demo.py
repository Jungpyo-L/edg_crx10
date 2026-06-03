#!/usr/bin/env python3
# Demo: adaptive pose approach with mock sensor feedback.
#
# Launch stack first:
#   ros2 launch edg_crx10 crx_control.launch.py use_mock:=true enable_servo:=true
#
# Then run:
#   ros2 run edg_crx10 adaptive_pose_demo

import numpy as np
import rclpy
from rclpy.node import Node

from edg_crx10.helper import Crx10Helper


def main() -> None:
    np.set_printoptions(precision=4)

    rclpy.init()
    node = Node("edg_adaptive_demo")
    helper = Crx10Helper(node)
    helper.sleep(1.0)

    target_position = [0.45, 0.0, 0.45]
    target_orientation = helper.quaternion_from_euler(np.pi, 0.0, -np.pi / 2.0)
    target_pose = helper.get_pose_obj(target_position, target_orientation)

    # Mock sensor: pretend we measure +Z offset that should be corrected in real time.
    mock_offset_m = 0.008

    def mock_sensor_feedback():
        current = helper.get_current_pose()
        if current is None:
            return (0.0, 0.0, 0.0)
        # Move down while Z is above target by mock_offset_m.
        z_error = (target_pose.pose.position.z + mock_offset_m) - current.pose.position.z
        return (0.0, 0.0, z_error)

    try:
        input("Press <Enter> for adaptive go_to_pose (servo + mock sensor)")
        ok = helper.go_to_pose_adaptive(
            target_pose,
            feedback_fn=mock_sensor_feedback,
            position_tolerance=0.004,
            coarse_approach=True,
        )
        current = helper.get_current_pose()
        if current is not None:
            print("final pose:", helper.pose_to_list(current))
        print("adaptive result:", ok)
    except KeyboardInterrupt:
        pass
    finally:
        helper.stop_servo()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
