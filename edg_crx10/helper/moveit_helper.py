#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Motion helper for Fanuc CRX10:
#   - pose_frame='tcp' (default): user poses are TCP in base_link; MoveIt uses flange
#   - go_to_pose              : MoveIt plan + execute (discrete motion)
#   - go_to_trajectory        : joint_trajectory_controller (smooth paths)
#   - go_to_pose_adaptive     : MoveIt Servo + sensor feedback (real-time)

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion, Twist, TwistStamped, Vector3
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints,
    MotionPlanRequest,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningOptions,
    PositionConstraint,
)
from moveit_msgs.srv import ServoCommandType
from scipy.spatial.transform import Rotation
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from edg_crx10.helper.default_pose import (
    load_default_flange_pose,
    load_joint_positions,
    package_config_path,
)

FeedbackFn = Callable[[], Sequence[float]]


class Crx10Helper:
    """Pose motion helper for Fanuc CRX10 using MoveIt 2."""

    def __init__(
        self,
        node: Node,
        planning_group: str = "manipulator",
        end_effector_link: str = "flange",
        planning_frame: str = "base_link",
        move_action_name: str = "/move_action",
        servo_node_name: str = "servo_node",
        velocity_scaling: float = 0.15,
        acceleration_scaling: float = 0.15,
        servo_linear_gain: float = 1.5,
        servo_max_linear_speed: float = 0.08,
        servo_max_angular_speed: float = 0.4,
        trajectory_controller_name: str = "joint_trajectory_controller",
        default_joint_names: Optional[Sequence[str]] = None,
        connect_move_group: bool = True,
        tool_offset_config_path: Optional[str] = None,
        load_default_tool_offset: bool = True,
        pose_frame: str = "tcp",
    ) -> None:
        pose_frame_lower = pose_frame.lower()
        if pose_frame_lower not in ("tcp", "flange"):
            raise ValueError("pose_frame must be 'tcp' or 'flange'")
        self._node = node
        self._planning_group = planning_group
        self._end_effector_link = end_effector_link
        self._planning_frame = planning_frame
        self._pose_frame = pose_frame_lower
        self._velocity_scaling = velocity_scaling
        self._acceleration_scaling = acceleration_scaling
        self._servo_node_name = servo_node_name
        self._servo_linear_gain = servo_linear_gain
        self._servo_max_linear_speed = servo_max_linear_speed
        self._servo_max_angular_speed = servo_max_angular_speed
        self._trajectory_controller_name = trajectory_controller_name
        self._default_joint_names = list(default_joint_names or ["J1", "J2", "J3", "J4", "J5", "J6"])

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node)

        self._move_client = None
        if connect_move_group:
            self._move_client = self._connect_action_client(MoveGroup, move_action_name)
            self._node.get_logger().info("Crx10Helper connected to MoveIt move_group.")

        self._twist_pub = None
        self._switch_command_type_client = None
        self._pause_servo_client = None
        self._servo_command_type = None
        self._servo_ready = False
        self._trajectory_action_client = None
        self._trajectory_topic_pub = None

        self._T_flange_tcp = np.eye(4)
        self._T_tcp_flange = np.eye(4)
        if load_default_tool_offset:
            offset_path = tool_offset_config_path
            if offset_path is None:
                default_offset = package_config_path("tool_offset.yaml")
                if default_offset.is_file():
                    offset_path = str(default_offset)
            if offset_path:
                self.load_tool_offset(offset_path)

        if self._pose_frame == "tcp":
            self._node.get_logger().info(
                "Crx10Helper pose_frame=tcp: positions/orientations are TCP in base_link; "
                "MoveIt goals are converted to flange internally."
            )

    @property
    def pose_frame(self) -> str:
        """User-facing pose frame: 'tcp' (default) or 'flange'."""
        return self._pose_frame

    def _user_pose_to_flange(self, pose: PoseStamped) -> PoseStamped:
        if self._pose_frame == "flange":
            return pose
        return self.tcp_to_flange_pose(pose)

    def _flange_pose_to_user(self, pose: PoseStamped) -> PoseStamped:
        if self._pose_frame == "flange":
            return pose
        return self.flange_to_tcp_pose(pose)

    def _pose_to_tcp_matrix(self, pose: PoseStamped) -> np.ndarray:
        if self._pose_frame == "tcp":
            return self.pose_to_matrix(pose)
        return self.flange_to_tcp_matrix(self.pose_to_matrix(pose))

    def _tcp_matrix_to_user_pose(
        self, tcp_transform: np.ndarray, frame_id: Optional[str]
    ) -> PoseStamped:
        if self._pose_frame == "tcp":
            return self.matrix_to_pose(tcp_transform, frame_id)
        return self.matrix_to_pose(
            self.tcp_to_flange_matrix(tcp_transform), frame_id
        )

    @staticmethod
    def quaternion_from_euler(
        roll: float, pitch: float, yaw: float, axes: str = "sxyz"
    ) -> Tuple[float, float, float, float]:
        """
        Base-frame roll/pitch/yaw (rad) -> quaternion (x, y, z, w).

        Uses extrinsic XYZ about base_link axes. Prefer this only to define a
        home/default orientation once; for A->B moves reuse capture_orientation().
        """
        if axes != "sxyz":
            raise ValueError("Only static 'sxyz' euler convention is supported.")
        quat = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat()
        return float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])

    @staticmethod
    def euler_from_quaternion(
        quat: Sequence[float], axes: str = "sxyz"
    ) -> Tuple[float, float, float]:
        """
        Quaternion (x, y, z, w) -> base-frame roll/pitch/yaw (rad).

        Inverse of quaternion_from_euler(); uses extrinsic XYZ about base_link.
        """
        if axes != "sxyz":
            raise ValueError("Only static 'sxyz' euler convention is supported.")
        rpy = Rotation.from_quat(
            [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        ).as_euler("xyz")
        return float(rpy[0]), float(rpy[1]), float(rpy[2])

    @staticmethod
    def _normalize_tool_axis(axis: str) -> str:
        axis_upper = axis.upper()
        if axis_upper not in ("X", "Y", "Z"):
            raise ValueError("axis must be 'X', 'Y', or 'Z'")
        return axis_upper

    @staticmethod
    def transform_from_position_quaternion(
        position: Sequence[float],
        quat: Sequence[float],
    ) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(
            [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        ).as_matrix()
        transform[:3, 3] = [float(position[0]), float(position[1]), float(position[2])]
        return transform

    @staticmethod
    def rotate_orientation_about_tool_axis(
        quat: Sequence[float], axis: str, angle_deg: float
    ) -> Tuple[float, float, float, float]:
        """
        Rotate orientation about a tool (flange) axis; pivot at flange origin.

        Post-multiply: R_new = R_current * R_axis(angle).
        """
        axis_key = Crx10Helper._normalize_tool_axis(axis)
        rotation = Rotation.from_quat(
            [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        ) * Rotation.from_euler(axis_key, math.radians(angle_deg))
        q = rotation.as_quat()
        return float(q[0]), float(q[1]), float(q[2]), float(q[3])

    @staticmethod
    def rotate_orientation_about_base_axis(
        quat: Sequence[float], axis: str, angle_deg: float
    ) -> Tuple[float, float, float, float]:
        """Rotate orientation about a fixed base_link axis; pivot at flange origin."""
        axis_key = Crx10Helper._normalize_tool_axis(axis).lower()
        rotation = Rotation.from_euler(axis_key, math.radians(angle_deg)) * Rotation.from_quat(
            [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        )
        q = rotation.as_quat()
        return float(q[0]), float(q[1]), float(q[2]), float(q[3])

    @staticmethod
    def orientation_from_pose(pose: PoseStamped) -> Tuple[float, float, float, float]:
        orientation = pose.pose.orientation
        return (
            float(orientation.x),
            float(orientation.y),
            float(orientation.z),
            float(orientation.w),
        )

    def capture_orientation(self) -> Tuple[float, float, float, float]:
        """Read the current pose quaternion in the active pose_frame from TF."""
        if not self.wait_for_robot_ready(timeout_sec=5.0):
            raise RuntimeError("Could not read current pose from TF.")
        current = self.get_current_pose()
        if current is None:
            raise RuntimeError("Could not read current pose from TF.")
        return self.orientation_from_pose(current)

    def wait_for_robot_ready(self, timeout_sec: float = 30.0) -> bool:
        """
        Spin the node until TF and /joint_states are available.

        Required before get_current_pose() in nodes that do not already spin
        (e.g. capture_default_pose).
        """
        deadline = time.monotonic() + timeout_sec
        last_log = 0.0

        while rclpy.ok() and time.monotonic() < deadline:
            tf_ready = self._tf_buffer.can_transform(
                self._planning_frame,
                self._end_effector_link,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.0),
            )
            if tf_ready:
                if self.get_current_joint_positions() is not None:
                    return True
            elif time.monotonic() - last_log >= 5.0:
                self._node.get_logger().info(
                    f"Waiting for TF {self._planning_frame}->{self._end_effector_link}..."
                )
                last_log = time.monotonic()

            rclpy.spin_once(self._node, timeout_sec=0.1)

        return False

    def get_pose_with_position(
        self,
        position: Sequence[float],
        orientation: Union[Sequence[float], Tuple[float, float, float, float]],
        frame_id: Optional[str] = None,
    ) -> PoseStamped:
        """Build a pose in pose_frame: new XYZ with a fixed orientation quaternion."""
        return self.get_pose_obj(position, orientation, frame_id)

    def go_to_position(
        self,
        position: Sequence[float],
        orientation: Union[Sequence[float], Tuple[float, float, float, float]],
        wait: bool = True,
        frame_id: Optional[str] = None,
    ) -> bool:
        """Move to XYZ in pose_frame while keeping the given orientation."""
        return self.go_to_pose(
            self.get_pose_with_position(position, orientation, frame_id),
            wait=wait,
        )

    def pose_to_matrix(self, pose: PoseStamped) -> np.ndarray:
        """Return 4x4 transform (base_link -> pose frame) for TCP math later."""
        transform = np.eye(4)
        quat = self.orientation_from_pose(pose)
        transform[:3, :3] = Rotation.from_quat(quat).as_matrix()
        transform[:3, 3] = [
            pose.pose.position.x,
            pose.pose.position.y,
            pose.pose.position.z,
        ]
        return transform

    def matrix_to_pose(
        self, transform: np.ndarray, frame_id: Optional[str] = None
    ) -> PoseStamped:
        """Convert a 4x4 transform back to PoseStamped."""
        rotation = transform[:3, :3]
        position = transform[:3, 3]
        quat = Rotation.from_matrix(rotation).as_quat()
        return self.get_pose_obj(position, quat, frame_id)

    def tool_offset_config_path(self) -> str:
        return str(package_config_path("tool_offset.yaml"))

    def set_tool_offset(
        self,
        position: Sequence[float],
        orientation: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """
        Set flange->TCP transform in code (same meaning as config/tool_offset.yaml).

        position/orientation are in the flange frame: T_flange_tcp.
        """
        self._T_flange_tcp = self.transform_from_position_quaternion(position, orientation)
        self._T_tcp_flange = np.linalg.inv(self._T_flange_tcp)

    def load_tool_offset(self, config_path: Optional[str] = None) -> None:
        """
        Load flange->TCP transform from YAML (default: config/tool_offset.yaml).

        With pose_frame='tcp' (default), go_to_pose/get_current_pose use TCP;
        MoveIt still plans to the flange link internally.
        """
        import yaml

        path = Path(config_path or self.tool_offset_config_path())
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        position = data.get("position", [0.0, 0.0, 0.0])
        orientation = data.get("orientation", [0.0, 0.0, 0.0, 1.0])
        self.set_tool_offset(position, orientation)
        self._node.get_logger().info(
            f"Loaded tool offset from {path}: flange->TCP xyz={list(position)}"
        )

    @property
    def has_tool_offset(self) -> bool:
        return not np.allclose(self._T_flange_tcp, np.eye(4))

    def flange_to_tcp_matrix(self, transform_base_flange: np.ndarray) -> np.ndarray:
        return transform_base_flange @ self._T_flange_tcp

    def tcp_to_flange_matrix(self, transform_base_tcp: np.ndarray) -> np.ndarray:
        return transform_base_tcp @ self._T_tcp_flange

    def flange_to_tcp_pose(self, flange_pose: PoseStamped) -> PoseStamped:
        tcp_transform = self.flange_to_tcp_matrix(self.pose_to_matrix(flange_pose))
        return self.matrix_to_pose(tcp_transform, flange_pose.header.frame_id)

    def tcp_to_flange_pose(self, tcp_pose: PoseStamped) -> PoseStamped:
        flange_transform = self.tcp_to_flange_matrix(self.pose_to_matrix(tcp_pose))
        return self.matrix_to_pose(flange_transform, tcp_pose.header.frame_id)

    def rotate_pose_about_flange_axis(
        self, pose: PoseStamped, axis: str, angle_deg: float
    ) -> PoseStamped:
        """Rotate about flange axes with pivot at the flange origin (in pose_frame)."""
        flange_pose = self._user_pose_to_flange(pose)
        position = [
            flange_pose.pose.position.x,
            flange_pose.pose.position.y,
            flange_pose.pose.position.z,
        ]
        new_quat = self.rotate_orientation_about_tool_axis(
            self.orientation_from_pose(flange_pose), axis, angle_deg
        )
        rotated_flange = self.get_pose_obj(position, new_quat, pose.header.frame_id)
        return self._flange_pose_to_user(rotated_flange)

    def rotate_pose_about_tcp_axis(
        self, pose: PoseStamped, axis: str, angle_deg: float
    ) -> PoseStamped:
        """
        Rotate about TCP axes with pivot at the TCP origin (pose in pose_frame).

        When tool_offset is identity, this matches rotate_pose_about_flange_axis().
        """
        tcp_transform = self._pose_to_tcp_matrix(pose)
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_euler(
            self._normalize_tool_axis(axis), math.radians(angle_deg)
        ).as_matrix()
        tcp_rotated = tcp_transform @ delta
        return self._tcp_matrix_to_user_pose(tcp_rotated, pose.header.frame_id)

    def default_joint_config_path(self) -> str:
        return str(package_config_path("initial_joint_positions.yaml"))

    def default_flange_pose_config_path(self) -> str:
        return str(package_config_path("default_flange_pose.yaml"))

    def load_default_flange_pose(
        self, config_path: Optional[str] = None
    ) -> PoseStamped:
        """Load the saved home flange pose from default_flange_pose.yaml (always flange)."""
        path = Path(config_path or self.default_flange_pose_config_path())
        return load_default_flange_pose(path)

    def load_default_pose(self, config_path: Optional[str] = None) -> PoseStamped:
        """Load the saved home pose in the active pose_frame."""
        flange_pose = self.load_default_flange_pose(config_path)
        return self._flange_pose_to_user(flange_pose)

    def get_default_orientation(
        self, config_path: Optional[str] = None
    ) -> Tuple[float, float, float, float]:
        """Return the saved home orientation quaternion in the active pose_frame."""
        return self.orientation_from_pose(self.load_default_pose(config_path))

    def go_to_default_joints(
        self,
        joint_config_path: Optional[str] = None,
        duration_sec: float = 2.0,
        wait: bool = True,
    ) -> bool:
        """
        Move to the home joint state (same as RViz mock startup / SRDF default).

        Joint values come from config/initial_joint_positions.yaml by default.
        """
        path = Path(joint_config_path or self.default_joint_config_path())
        joint_map = load_joint_positions(path)
        positions = [joint_map[name] for name in self._default_joint_names]
        trajectory = self.build_joint_trajectory(
            self.joint_names, [positions], [duration_sec]
        )
        return self.go_to_trajectory(trajectory, wait=wait)

    def go_to_default_pose(
        self, config_path: Optional[str] = None, wait: bool = True
    ) -> bool:
        """Move to the saved home pose (YAML stores flange; TCP users see the same physical pose)."""
        return self._go_to_flange_pose(
            self.load_default_flange_pose(config_path), wait=wait
        )

    def get_pose_obj(
        self,
        position: Sequence[float],
        orientation: Union[Sequence[float], Tuple[float, float, float, float]],
        frame_id: Optional[str] = None,
    ) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = frame_id or self._planning_frame
        pose.pose.position = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
        pose.pose.orientation = Quaternion(
            x=float(orientation[0]),
            y=float(orientation[1]),
            z=float(orientation[2]),
            w=float(orientation[3]),
        )
        return pose

    def go_to_pose(self, pose: PoseStamped, wait: bool = True) -> bool:
        """Plan and execute a motion to the target pose in pose_frame (MoveIt move_group)."""
        flange_pose = self._user_pose_to_flange(pose)
        return self._go_to_flange_pose(flange_pose, wait=wait)

    def _go_to_flange_pose(self, pose: PoseStamped, wait: bool = True) -> bool:
        """Plan and execute a motion to a flange pose (MoveIt internal)."""
        if self._move_client is None:
            raise RuntimeError("MoveIt is not connected (connect_move_group=False).")
        pose.header.frame_id = pose.header.frame_id or self._planning_frame
        goal = MoveGroup.Goal()
        goal.request = self._make_motion_plan_request(pose)
        goal.planning_options = PlanningOptions()
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3

        send_future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self._node.get_logger().error("MoveIt rejected the motion goal.")
            return False

        if not wait:
            return True

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self._node, result_future)
        result = result_future.result().result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            self._node.get_logger().error(
                "MoveIt failed: "
                f"{self._moveit_error_name(result.error_code.val)} "
                f"({result.error_code.val})"
            )
            return False
        return True

    @staticmethod
    def _moveit_error_name(code: int) -> str:
        for name, value in MoveItErrorCodes.__dict__.items():
            if name.isupper() and value == code:
                return name
        return "UNKNOWN_ERROR"

    @staticmethod
    def build_joint_trajectory(
        joint_names: Sequence[str],
        waypoints: Sequence[Sequence[float]],
        times_from_start_sec: Sequence[float],
        velocities: Optional[Sequence[Sequence[float]]] = None,
    ) -> JointTrajectory:
        """
        Build a JointTrajectory from joint waypoints and timestamps.

        waypoints: list of [J1..J6] positions in radians for each point.
        times_from_start_sec: monotonically increasing times in seconds.
        """
        if len(waypoints) != len(times_from_start_sec):
            raise ValueError("waypoints and times_from_start_sec must have the same length.")
        if len(waypoints) == 0:
            raise ValueError("At least one trajectory point is required.")

        trajectory = JointTrajectory()
        trajectory.joint_names = list(joint_names)

        for index, (positions, time_sec) in enumerate(zip(waypoints, times_from_start_sec)):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in positions]
            if velocities is not None:
                point.velocities = [float(v) for v in velocities[index]]
            sec = int(time_sec)
            point.time_from_start.sec = sec
            point.time_from_start.nanosec = int(round((time_sec - sec) * 1e9))
            trajectory.points.append(point)

        return trajectory

    def go_to_trajectory(self, trajectory: JointTrajectory, wait: bool = True) -> bool:
        """
        Execute a joint trajectory via joint_trajectory_controller.

        Uses the FollowJointTrajectory action when wait=True, otherwise publishes
        to the controller topic.
        """
        trajectory = self._normalize_trajectory(trajectory)
        if wait:
            return self._execute_trajectory_action(trajectory)
        self._publish_trajectory_topic(trajectory)
        return True

    def get_current_joint_positions(self) -> Optional[List[float]]:
        """Return current arm joint positions in default_joint_names order."""
        from sensor_msgs.msg import JointState

        future = rclpy.task.Future()

        def callback(msg: JointState) -> None:
            if not future.done():
                future.set_result((list(msg.name), list(msg.position)))

        sub = self._node.create_subscription(JointState, "/joint_states", callback, 10)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        self._node.destroy_subscription(sub)

        if not future.done():
            self._node.get_logger().warn("Timed out waiting for /joint_states.")
            return None

        names, positions = future.result()
        name_to_pos = dict(zip(names, positions))
        try:
            return [float(name_to_pos[name]) for name in self._default_joint_names]
        except KeyError as exc:
            self._node.get_logger().error(f"Missing joint in /joint_states: {exc}")
            return None

    def go_to_pose_adaptive(
        self,
        target_pose: PoseStamped,
        feedback_fn: Optional[FeedbackFn] = None,
        position_tolerance: float = 0.003,
        orientation_tolerance: float = 0.05,
        max_duration: float = 30.0,
        rate_hz: float = 50.0,
        coarse_approach: bool = True,
        coarse_position_tolerance: float = 0.02,
    ) -> bool:
        """
        Real-time pose approach using MoveIt Servo and optional sensor feedback.

        feedback_fn: callable returning (dx, dy, dz) correction in planning_frame [m].
                     Example: force sensor pushing tool away from surface.
        """
        target_pose.header.frame_id = target_pose.header.frame_id or self._planning_frame

        if coarse_approach:
            self._node.get_logger().info("Adaptive: coarse approach with MoveIt...")
            if not self.go_to_pose(target_pose):
                self._node.get_logger().warn(
                    "Coarse approach failed; continuing with servo-only correction."
                )
            else:
                current = self.get_current_pose()
                if current is not None:
                    pos_err = self._position_error(current, target_pose)
                    if math.sqrt(sum(v * v for v in pos_err)) <= coarse_position_tolerance:
                        if feedback_fn is None:
                            self._node.get_logger().info("Adaptive: already at target.")
                            return True

        if not self._ensure_servo_ready(ServoCommandType.Request.TWIST):
            return False

        self._node.get_logger().info("Adaptive: servo feedback loop running...")
        period = 1.0 / rate_hz
        deadline = time.monotonic() + max_duration

        try:
            while rclpy.ok() and time.monotonic() < deadline:
                current = self.get_current_pose()
                if current is None:
                    time.sleep(period)
                    continue

                pos_err = list(self._position_error(current, target_pose))
                if feedback_fn is not None:
                    correction = feedback_fn()
                    pos_err[0] += float(correction[0])
                    pos_err[1] += float(correction[1])
                    pos_err[2] += float(correction[2])

                pos_norm = math.sqrt(sum(v * v for v in pos_err))
                orient_err = self._orientation_error(current, target_pose)

                if pos_norm <= position_tolerance and orient_err <= orientation_tolerance:
                    self._node.get_logger().info(
                        f"Adaptive: target reached (pos_err={pos_norm:.4f} m)."
                    )
                    return True

                twist = self._error_to_twist(pos_err, orient_err)
                self._publish_servo_twist(twist)
                time.sleep(period)

            self._node.get_logger().error("Adaptive: timed out before reaching target.")
            return False
        finally:
            self.stop_servo()

    def stop_servo(self) -> None:
        """Stop publishing servo commands."""
        if self._twist_pub is not None:
            self._publish_servo_twist(Twist())
        if self._pause_servo_client is not None and self._pause_servo_client.service_is_ready():
            request = SetBool.Request()
            request.data = True
            future = self._pause_servo_client.call_async(request)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=1.0)
        self._servo_command_type = None

    def get_current_flange_pose(self) -> Optional[PoseStamped]:
        """Return the current flange pose in base_link from TF."""
        try:
            transform = self._tf_buffer.lookup_transform(
                self._planning_frame,
                self._end_effector_link,
                rclpy.time.Time(),
                timeout=Duration(seconds=2.0),
            )
        except Exception as exc:
            self._node.get_logger().warn(f"Could not lookup transform: {exc}")
            return None

        pose = PoseStamped()
        pose.header = transform.header
        pose.pose.position.x = transform.transform.translation.x
        pose.pose.position.y = transform.transform.translation.y
        pose.pose.position.z = transform.transform.translation.z
        pose.pose.orientation = transform.transform.rotation
        return pose

    def get_current_pose(self) -> Optional[PoseStamped]:
        """Return the current pose in pose_frame (TCP by default)."""
        flange_pose = self.get_current_flange_pose()
        if flange_pose is None:
            return None
        return self._flange_pose_to_user(flange_pose)

    def get_current_tcp_pose(self) -> Optional[PoseStamped]:
        """Return the current TCP pose in base_link (always TCP, ignores pose_frame)."""
        flange_pose = self.get_current_flange_pose()
        if flange_pose is None:
            return None
        return self.flange_to_tcp_pose(flange_pose)

    def pose_to_list(self, pose: PoseStamped) -> List[float]:
        p = pose.pose
        return [
            p.position.x,
            p.position.y,
            p.position.z,
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
            p.orientation.w,
        ]

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    @property
    def joint_names(self) -> List[str]:
        return list(self._default_joint_names)

    def _connect_action_client(self, action_type, preferred_name: str):
        candidates = [preferred_name, "move_action", "/move_action", "/move_group/move_action"]
        for action_name in dict.fromkeys(candidates):
            client = ActionClient(self._node, action_type, action_name)
            if client.wait_for_server(timeout_sec=5.0):
                self._node.get_logger().info(f"Using action server: {action_name}")
                return client
        raise RuntimeError(
            "MoveIt move_action not available. Launch the stack first: "
            "'ros2 launch edg_crx10 crx_control.launch.py use_mock:=true'"
        )

    def _normalize_trajectory(self, trajectory: JointTrajectory) -> JointTrajectory:
        if not trajectory.joint_names:
            trajectory.joint_names = list(self._default_joint_names)
        if not trajectory.points:
            raise ValueError("JointTrajectory must contain at least one point.")
        trajectory.header.stamp = self._node.get_clock().now().to_msg()
        return trajectory

    def _trajectory_action_name(self) -> str:
        return f"/{self._trajectory_controller_name}/follow_joint_trajectory"

    def _trajectory_topic_name(self) -> str:
        return f"/{self._trajectory_controller_name}/joint_trajectory"

    def _get_trajectory_action_client(self) -> ActionClient:
        if self._trajectory_action_client is None:
            self._trajectory_action_client = ActionClient(
                self._node, FollowJointTrajectory, self._trajectory_action_name()
            )
        if not self._trajectory_action_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError(
                f"Trajectory action not available: {self._trajectory_action_name()}. "
                "Ensure joint_trajectory_controller is running."
            )
        return self._trajectory_action_client

    def _execute_trajectory_action(self, trajectory: JointTrajectory) -> bool:
        client = self._get_trajectory_action_client()
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory

        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self._node.get_logger().error("joint_trajectory_controller rejected the goal.")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self._node, result_future)
        result = result_future.result().result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            self._node.get_logger().error(
                f"Trajectory execution failed with error code {result.error_code}."
            )
            return False
        return True

    def _publish_trajectory_topic(self, trajectory: JointTrajectory) -> None:
        if self._trajectory_topic_pub is None:
            self._trajectory_topic_pub = self._node.create_publisher(
                JointTrajectory, self._trajectory_topic_name(), 10
            )
        self._trajectory_topic_pub.publish(trajectory)

    def _ensure_servo_ready(self, command_type: int) -> bool:
        prefix = f"/{self._servo_node_name}"

        if self._switch_command_type_client is None:
            self._switch_command_type_client = self._node.create_client(
                ServoCommandType, f"{prefix}/switch_command_type"
            )
            self._pause_servo_client = self._node.create_client(SetBool, f"{prefix}/pause_servo")
            self._twist_pub = self._node.create_publisher(
                TwistStamped, f"{prefix}/delta_twist_cmds", 10
            )

        if not self._switch_command_type_client.wait_for_service(timeout_sec=15.0):
            self._node.get_logger().error(
                "MoveIt Servo not available. Relaunch with enable_servo:=true."
            )
            return False

        if self._servo_command_type != command_type:
            switch_request = ServoCommandType.Request()
            switch_request.command_type = command_type
            switch_future = self._switch_command_type_client.call_async(switch_request)
            rclpy.spin_until_future_complete(self._node, switch_future, timeout_sec=5.0)
            if not switch_future.result().success:
                self._node.get_logger().error(
                    f"Failed to switch Servo to command type {command_type}."
                )
                return False
            self._servo_command_type = command_type

        if self._pause_servo_client.wait_for_service(timeout_sec=5.0):
            unpause_request = SetBool.Request()
            unpause_request.data = False
            unpause_future = self._pause_servo_client.call_async(unpause_request)
            rclpy.spin_until_future_complete(self._node, unpause_future, timeout_sec=5.0)

        mode = "TWIST" if command_type == ServoCommandType.Request.TWIST else "POSE"
        self._node.get_logger().info(f"MoveIt Servo ready ({mode} mode).")
        self._servo_ready = True
        return True

    def _publish_servo_twist(self, twist: Twist) -> None:
        if self._twist_pub is None:
            return
        msg = TwistStamped()
        msg.header.frame_id = self._planning_frame
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.twist = twist
        self._twist_pub.publish(msg)

    def _position_error(
        self, current: PoseStamped, target: PoseStamped
    ) -> Tuple[float, float, float]:
        return (
            target.pose.position.x - current.pose.position.x,
            target.pose.position.y - current.pose.position.y,
            target.pose.position.z - current.pose.position.z,
        )

    def _orientation_error(self, current: PoseStamped, target: PoseStamped) -> float:
        q_current = [
            current.pose.orientation.x,
            current.pose.orientation.y,
            current.pose.orientation.z,
            current.pose.orientation.w,
        ]
        q_target = [
            target.pose.orientation.x,
            target.pose.orientation.y,
            target.pose.orientation.z,
            target.pose.orientation.w,
        ]
        r_current = Rotation.from_quat(q_current)
        r_target = Rotation.from_quat(q_target)
        delta = r_target * r_current.inv()
        return float(delta.magnitude())

    def _error_to_twist(self, pos_err: Sequence[float], orient_err: float) -> Twist:
        twist = Twist()
        scale = self._servo_linear_gain
        twist.linear.x = self._clamp(pos_err[0] * scale, self._servo_max_linear_speed)
        twist.linear.y = self._clamp(pos_err[1] * scale, self._servo_max_linear_speed)
        twist.linear.z = self._clamp(pos_err[2] * scale, self._servo_max_linear_speed)
        twist.angular.z = self._clamp(orient_err * 0.5, self._servo_max_angular_speed)
        return twist

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    def _make_motion_plan_request(self, target_pose: PoseStamped) -> MotionPlanRequest:
        request = MotionPlanRequest()
        request.group_name = self._planning_group
        request.num_planning_attempts = 10
        request.allowed_planning_time = 5.0
        request.max_velocity_scaling_factor = self._velocity_scaling
        request.max_acceleration_scaling_factor = self._acceleration_scaling
        request.goal_constraints = [self._make_pose_constraints(target_pose)]
        return request

    def _make_pose_constraints(self, target_pose: PoseStamped) -> Constraints:
        constraints = Constraints()

        position = PositionConstraint()
        position.header = target_pose.header
        position.link_name = self._end_effector_link
        position.target_point_offset = Vector3(x=0.0, y=0.0, z=0.0)

        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.001]

        region_pose = Pose()
        region_pose.position = target_pose.pose.position
        region_pose.orientation.w = 1.0

        position.constraint_region.primitives.append(sphere)
        position.constraint_region.primitive_poses.append(region_pose)
        position.weight = 1.0

        orientation = OrientationConstraint()
        orientation.header = target_pose.header
        orientation.link_name = self._end_effector_link
        orientation.orientation = target_pose.pose.orientation
        orientation.absolute_x_axis_tolerance = 0.01
        orientation.absolute_y_axis_tolerance = 0.01
        orientation.absolute_z_axis_tolerance = 0.01
        orientation.weight = 1.0

        constraints.position_constraints.append(position)
        constraints.orientation_constraints.append(orientation)
        return constraints
