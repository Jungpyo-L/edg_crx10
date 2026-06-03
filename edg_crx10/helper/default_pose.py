#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Load/save the cell default pose (joints + flange pose in base_link).

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import yaml
from geometry_msgs.msg import Point, PoseStamped, Quaternion

_JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6")


def package_config_path(filename: str) -> Path:
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("edg_crx10")) / "config" / filename


def load_joint_positions(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Joint config must be a mapping: {path}")
    return {name: float(data[name]) for name in _JOINT_NAMES if name in data}


def load_default_flange_pose_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Default pose config must be a mapping: {path}")
    return data


def flange_pose_from_config(
    config: Dict[str, Any], frame_id_fallback: str = "base_link"
) -> PoseStamped:
    position = config.get("position")
    orientation = config.get("orientation")
    if position is None or orientation is None:
        raise ValueError("Default pose config must define position and orientation.")
    pose = PoseStamped()
    pose.header.frame_id = str(config.get("frame_id", frame_id_fallback))
    pose.pose.position = Point(
        x=float(position[0]), y=float(position[1]), z=float(position[2])
    )
    pose.pose.orientation = Quaternion(
        x=float(orientation[0]),
        y=float(orientation[1]),
        z=float(orientation[2]),
        w=float(orientation[3]),
    )
    return pose


def load_default_flange_pose(path: Path) -> PoseStamped:
    return flange_pose_from_config(load_default_flange_pose_config(path))


def default_orientation_from_config(
    config: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    orientation = config.get("orientation")
    if orientation is None or len(orientation) != 4:
        raise ValueError("Default pose config must define orientation: [qx, qy, qz, qw]")
    return (
        float(orientation[0]),
        float(orientation[1]),
        float(orientation[2]),
        float(orientation[3]),
    )


def pose_and_joints_to_config(
    pose: PoseStamped,
    joint_positions: Sequence[float],
    joint_names: Sequence[str],
) -> Dict[str, Any]:
    joints = {
        str(name): float(value) for name, value in zip(joint_names, joint_positions)
    }
    return {
        "frame_id": pose.header.frame_id or "base_link",
        "position": [
            float(pose.pose.position.x),
            float(pose.pose.position.y),
            float(pose.pose.position.z),
        ],
        "orientation": [
            float(pose.pose.orientation.x),
            float(pose.pose.orientation.y),
            float(pose.pose.orientation.z),
            float(pose.pose.orientation.w),
        ],
        "joints": joints,
    }


def write_default_flange_pose_config(path: Path | str, config: Dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Default flange pose in base_link at the cell home configuration.\n"
        "# Keep joints in sync with config/initial_joint_positions.yaml and SRDF default.\n"
        "# Regenerate after changing home joints:\n"
        "#   ros2 run edg_crx10 capture_default_pose --output src/edg_crx10/config/default_flange_pose.yaml\n"
    )
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(header)
        yaml.safe_dump(config, handle, sort_keys=False, default_flow_style=False)
