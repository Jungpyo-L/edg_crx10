import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder


def _load_initial_joint_positions(config_path: str) -> dict[str, str]:
    path = Path(config_path)
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return {
        f"initial_{joint.lower()}": str(float(data[joint]))
        for joint in ("J1", "J2", "J3", "J4", "J5", "J6")
        if joint in data
    }


def _xacro_joint_position_args(config_path: str) -> list[str]:
    args: list[str] = []
    for key, value in _load_initial_joint_positions(config_path).items():
        args.extend([" ", f"{key}:={value}"])
    return args


def _cell_urdf_path() -> str:
    return os.path.join(
        get_package_share_directory("edg_crx10"), "urdf", "crx10ia_cell.urdf.xacro"
    )


def _mock_control_nodes(ros2_control_config, initial_joint_positions_file):
    robot_description = Command(
        [
            PathJoinSubstitution([FindExecutable(name="xacro")]),
            " ",
            PathJoinSubstitution(
                [FindPackageShare("edg_crx10"), "urdf", "crx10ia_cell.urdf.xacro"]
            ),
            " ",
            "robot_ip:=1.1.1.1",
            " ",
            "use_mock:=true",
            *_xacro_joint_position_args(initial_joint_positions_file),
        ]
    )
    robot_description = {
        "robot_description": ParameterValue(value=robot_description, value_type=str)
    }
    ros_parameters = [robot_description, ros2_control_config]

    controller_spawners = [
        ExecuteProcess(
            cmd=[
                "ros2 run controller_manager spawner --controller-manager-timeout 180 "
                + controller
            ],
            shell=True,
            output="screen",
        )
        for controller in (
            "joint_state_broadcaster",
            "joint_trajectory_controller",
            "fanuc_gpio_controller",
            "fanuc_force_sensor_broadcaster",
            "force_torque_sensor_broadcaster",
        )
    ]

    return [
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=ros_parameters,
            output="both",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="both",
            parameters=[robot_description],
        ),
        Node(
            package="slider_publisher",
            executable="slider_gui_node",
            name="slider_gui_node",
            output="both",
        ),
        *controller_spawners,
    ]


def _moveit_config(
    context, robot_model, robot_ip, use_mock, initial_joint_positions_file, for_move_group: bool
):
    description_arguments = {
        "robot_ip": robot_ip.perform(context),
        "use_mock": use_mock.perform(context),
        "gpio_configuration": "",
    }
    if use_mock.perform(context).lower() in ("true", "1", "yes"):
        description_arguments.update(
            _load_initial_joint_positions(initial_joint_positions_file)
        )
    builder = (
        MoveItConfigsBuilder(
            robot_model.perform(context), package_name="fanuc_moveit_config"
        )
        .robot_description(
            file_path=_cell_urdf_path(), mappings=description_arguments
        )
        .robot_description_semantic(
            file_path=f"srdf/{robot_model.perform(context)}.srdf"
        )
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .planning_pipelines(pipelines=["ompl"])
    )
    if for_move_group:
        builder = (
            builder.trajectory_execution(file_path="config/moveit_controllers.yaml")
            .planning_scene_monitor(
                publish_robot_description=True, publish_robot_description_semantic=True
            )
        )
    return builder.to_moveit_configs()


def launch_setup(context, *args, **kwargs):
    robot_model = LaunchConfiguration("robot_model")
    robot_ip = LaunchConfiguration("robot_ip")
    ros2_control_config = LaunchConfiguration("ros2_control_config")
    gpio_configuration = LaunchConfiguration("gpio_configuration")
    use_mock = LaunchConfiguration("use_mock")
    enable_servo = LaunchConfiguration("enable_servo")
    enable_cell_environment = LaunchConfiguration("enable_cell_environment")
    sync_rviz_goal = LaunchConfiguration("sync_rviz_goal")
    initial_joint_positions_file = LaunchConfiguration("initial_joint_positions_file")

    nodes = []

    nodes.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution(
                    [
                        FindPackageShare("fanuc_hardware_interface"),
                        "launch",
                        "fanuc_physical_control.launch.py",
                    ]
                )
            ),
            launch_arguments={
                "robot_model": robot_model,
                "robot_series": "crx",
                "robot_ip": robot_ip,
                "gpio_configuration": gpio_configuration,
                "ros2_control_config": ros2_control_config,
                "launch_rviz": "false",
                "use_mock": use_mock,
            }.items(),
            condition=UnlessCondition(use_mock),
        )
    )

    if use_mock.perform(context).lower() in ("true", "1", "yes"):
        nodes.extend(
            _mock_control_nodes(
                ros2_control_config, initial_joint_positions_file.perform(context)
            )
        )

    moveit_config = _moveit_config(
        context,
        robot_model,
        robot_ip,
        use_mock,
        initial_joint_positions_file.perform(context),
        for_move_group=True,
    )

    nodes.append(
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            output="log",
            parameters=[moveit_config.to_dict()],
        )
    )

    rviz_file = PathJoinSubstitution(
        [FindPackageShare("edg_crx10"), "rviz", "crx_control.rviz"]
    )
    nodes.append(
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="both",
            parameters=[
                moveit_config.robot_description,
                moveit_config.robot_description_semantic,
                moveit_config.planning_pipelines,
                moveit_config.robot_description_kinematics,
                moveit_config.joint_limits,
            ],
            arguments=["--display-config", rviz_file],
        )
    )

    cell_environment_config = os.path.join(
        get_package_share_directory("edg_crx10"), "config", "cell_environment.yaml"
    )
    nodes.append(
        Node(
            package="edg_crx10",
            executable="cell_environment",
            name="cell_environment",
            output="screen",
            parameters=[{"config_file": cell_environment_config}],
            condition=IfCondition(enable_cell_environment),
        )
    )

    nodes.append(
        Node(
            package="edg_crx10",
            executable="sync_rviz_goal",
            name="sync_rviz_goal",
            output="screen",
            condition=IfCondition(sync_rviz_goal),
        )
    )

    if enable_servo.perform(context).lower() in ("true", "1", "yes"):
        servo_yaml = os.path.join(
            get_package_share_directory("edg_crx10"), "config", "servo.yaml"
        )
        nodes.append(
            Node(
                package="moveit_servo",
                executable="servo_node",
                name="servo_node",
                output="screen",
                parameters=[
                    servo_yaml,
                    {"update_period": 0.01},
                    {"planning_group_name": "manipulator"},
                    moveit_config.robot_description,
                    moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics,
                    moveit_config.joint_limits,
                ],
                condition=IfCondition(enable_servo),
            )
        )

    return nodes


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_model", default_value="crx10ia"),
            DeclareLaunchArgument("robot_ip", default_value="192.168.1.100"),
            DeclareLaunchArgument("use_mock", default_value="false"),
            DeclareLaunchArgument(
                "ros2_control_config",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("fanuc_hardware_interface"),
                        "config",
                        "ros2_controllers.yaml",
                    ]
                ),
            ),
            DeclareLaunchArgument(
                "gpio_configuration",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("fanuc_hardware_interface"),
                        "config",
                        "example_gpio_config.yaml",
                    ]
                ),
            ),
            DeclareLaunchArgument(
                "enable_servo",
                default_value="true",
                description="Start MoveIt Servo for adaptive real-time motion.",
            ),
            DeclareLaunchArgument(
                "enable_cell_environment",
                default_value="true",
                description="Load table/plate collision objects into the MoveIt planning scene.",
            ),
            DeclareLaunchArgument(
                "sync_rviz_goal",
                default_value="true",
                description="Sync MoveIt RViz goal ghost to current robot pose after launch.",
            ),
            DeclareLaunchArgument(
                "initial_joint_positions_file",
                default_value=os.path.join(
                    get_package_share_directory("edg_crx10"),
                    "config",
                    "initial_joint_positions.yaml",
                ),
                description="Mock startup joint positions (radians) passed to the cell URDF.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
