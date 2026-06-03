#!/usr/bin/env python3
# Copyright 2026 EDG
#
# Build MoveIt PlanningScene messages from cell_environment.yaml.

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AllowedCollisionMatrix,
    CollisionObject,
    ObjectColor,
    PlanningScene,
)
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA


_DEFAULT_OBJECT_COLOR = [0.5, 0.5, 0.5, 1.0]


_PRIMITIVE_TYPES = {
    "box": SolidPrimitive.BOX,
    "sphere": SolidPrimitive.SPHERE,
    "cylinder": SolidPrimitive.CYLINDER,
    "cone": SolidPrimitive.CONE,
}


def load_cell_environment_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Cell environment config must be a mapping: {path}")
    return data


def _pose_from_config(pose_cfg: Dict[str, Any]) -> Pose:
    position = pose_cfg.get("position", [0.0, 0.0, 0.0])
    orientation = pose_cfg.get("orientation", [0.0, 0.0, 0.0, 1.0])
    pose = Pose()
    pose.position.x = float(position[0])
    pose.position.y = float(position[1])
    pose.position.z = float(position[2])
    pose.orientation.x = float(orientation[0])
    pose.orientation.y = float(orientation[1])
    pose.orientation.z = float(orientation[2])
    pose.orientation.w = float(orientation[3])
    return pose


def _color_from_config(object_cfg: Dict[str, Any]) -> ColorRGBA:
    rgba = object_cfg.get("color", _DEFAULT_OBJECT_COLOR)
    color = ColorRGBA()
    color.r = float(rgba[0])
    color.g = float(rgba[1])
    color.b = float(rgba[2])
    color.a = float(rgba[3]) if len(rgba) > 3 else 1.0
    return color


def collision_object_from_config(
    object_cfg: Dict[str, Any], frame_id: str
) -> CollisionObject:
    obj_type = str(object_cfg["type"]).lower()
    if obj_type not in _PRIMITIVE_TYPES:
        raise ValueError(f"Unsupported primitive type: {obj_type}")

    obj = CollisionObject()
    obj.header.frame_id = frame_id
    obj.id = str(object_cfg["id"])
    obj.operation = CollisionObject.ADD

    primitive = SolidPrimitive()
    primitive.type = _PRIMITIVE_TYPES[obj_type]
    primitive.dimensions = [float(value) for value in object_cfg["dimensions"]]

    obj.primitives.append(primitive)
    obj.primitive_poses.append(_pose_from_config(object_cfg["pose"]))
    return obj


def allowed_collision_matrix(
    pairs: Iterable[Sequence[str]], entry_names: List[str]
) -> AllowedCollisionMatrix:
    name_to_index = {name: index for index, name in enumerate(entry_names)}
    matrix = AllowedCollisionMatrix()
    matrix.entry_names = list(entry_names)
    matrix.entry_values = [
        AllowedCollisionEntry(enabled=[False] * len(entry_names))
        for _ in entry_names
    ]

    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"Allowed collision pair must have two names: {pair}")
        first, second = str(pair[0]), str(pair[1])
        if first not in name_to_index or second not in name_to_index:
            raise ValueError(
                f"Allowed collision pair references unknown name(s): {pair}"
            )
        i, j = name_to_index[first], name_to_index[second]
        matrix.entry_values[i].enabled[j] = True
        matrix.entry_values[j].enabled[i] = True

    return matrix


def planning_scene_from_config(config: Dict[str, Any]) -> PlanningScene:
    """
    Build a diff planning scene with cell collision objects.

    Does not set allowed_collision_matrix: sending a partial ACM would replace
    MoveIt's SRDF self-collision rules (e.g. J1_link/J2_link Adjacent) and cause
    false START_STATE_IN_COLLISION errors.
    """
    frame_id = str(config.get("frame_id", "world"))
    objects_cfg = config.get("objects", [])
    if not objects_cfg:
        raise ValueError("Cell environment config must define at least one object")

    scene = PlanningScene()
    scene.is_diff = True

    for object_cfg in objects_cfg:
        scene.world.collision_objects.append(
            collision_object_from_config(object_cfg, frame_id)
        )
        object_color = ObjectColor()
        object_color.id = str(object_cfg["id"])
        object_color.color = _color_from_config(object_cfg)
        scene.object_colors.append(object_color)

    # allowed_collisions in YAML is intentionally NOT applied here — see module note
    # at planning_scene_from_config docstring.

    return scene


def planning_scene_from_yaml(path: Path) -> PlanningScene:
    return planning_scene_from_config(load_cell_environment_config(path))
