#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Load permanent table/wall collision geometry into the MoveIt planning scene.

from __future__ import annotations

import sys
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node

from edg_crx10.helper.planning_scene import planning_scene_from_yaml


class CellEnvironmentNode(Node):
    def __init__(self) -> None:
        super().__init__("cell_environment")

        default_config = Path(get_package_share_directory("edg_crx10")) / "config" / "cell_environment.yaml"
        config_path = Path(
            self.declare_parameter("config_file", str(default_config)).value
        )
        apply_service = self.declare_parameter(
            "apply_planning_scene_service", "/apply_planning_scene"
        ).value

        if not config_path.is_file():
            self.get_logger().error(f"Cell environment config not found: {config_path}")
            raise FileNotFoundError(config_path)

        self.get_logger().info(f"Loading cell environment from: {config_path}")
        try:
            scene = planning_scene_from_yaml(config_path)
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().error(
                f"Invalid cell environment config (check numeric pose values): {exc}"
            )
            raise
        object_ids = [obj.id for obj in scene.world.collision_objects]

        client = self.create_client(ApplyPlanningScene, apply_service)
        while rclpy.ok() and not client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(
                f"Waiting for MoveIt planning scene service: {apply_service}"
            )

        request = ApplyPlanningScene.Request()
        request.scene = scene
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)

        if future.result() is None:
            self.get_logger().error("Failed to call apply_planning_scene")
            raise RuntimeError("apply_planning_scene call failed")

        if not future.result().success:
            self.get_logger().error("MoveIt rejected the cell environment scene update")
            raise RuntimeError("apply_planning_scene returned success=false")

        self.get_logger().info(
            f"Loaded cell environment ({len(object_ids)} objects): {', '.join(object_ids)}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CellEnvironmentNode()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main(sys.argv)
